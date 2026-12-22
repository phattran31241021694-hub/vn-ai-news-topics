"""Nhánh mô hình chủ đề: LDA, LSI, HDP (gensim), NMF (sklearn). Người phụ trách: Phát; BERTopic: Trí.

Quy ước: mọi hàm trả về (top_words, doc_topic)
  top_words: list[list[str]], mỗi chủ đề 10 từ (chỉ từ đơn, để tính coherence cùng một từ điển)
  doc_topic: ma trận N x K, mỗi hàng là điểm thành viên tổng bằng 1 (dùng cho nhãn mờ)
             LSI cho trọng số âm/dương nên doc_topic của LSI chỉ dùng để lấy chủ đề lớn nhất.
Ngoại lệ: NMF trả thêm model (app dùng để dự đoán bài mới); BERTopic trả (top_words, labels, probs).
Nhãn cứng của một bài = argmax(doc_topic).
"""
from collections import Counter

import numpy as np
from sklearn.decomposition import NMF
from sklearn.preprocessing import normalize

TOP_N = 10


def bow_corpus(tokens: list[list[str]]):
    from gensim.corpora import Dictionary
    d = Dictionary(tokens)
    d.filter_extremes(no_below=5, no_above=0.5, keep_n=None)
    return d, [d.doc2bow(t) for t in tokens]


def _to_matrix(doc_vectors, n_topics: int, n_docs: int) -> np.ndarray:
    """Vector thưa của gensim [(chủ đề, điểm), ...] mỗi bài -> ma trận dày N x K."""
    from gensim.matutils import corpus2dense
    return corpus2dense(doc_vectors, n_topics, n_docs, dtype=float).T


def run_lda(dictionary, corpus, k: int, seed: int, passes: int = 10):
    from gensim.models import LdaMulticore
    lda = LdaMulticore(corpus, id2word=dictionary, num_topics=k, passes=passes, random_state=seed,
                       workers=3, chunksize=2000)
    top = [[w for w, _ in lda.show_topic(t, TOP_N)] for t in range(k)]
    M = _to_matrix(lda.get_document_topics(corpus, minimum_probability=0.0), k, len(corpus))
    return top, normalize(M, norm="l1")


def run_lsi(dictionary, corpus, k: int, seed: int):
    from gensim.models import LsiModel, TfidfModel
    weighted = TfidfModel(corpus)[corpus]
    lsi = LsiModel(weighted, id2word=dictionary, num_topics=k, random_seed=seed)
    # trọng số LSI có dấu: lấy các từ có trọng số DƯƠNG lớn nhất
    top = [[w for w, _ in sorted(lsi.show_topic(t, topn=200), key=lambda x: -x[1])[:TOP_N]] for t in range(k)]
    return top, _to_matrix(lsi[weighted], k, len(corpus))


def run_hdp(dictionary, corpus, seed: int, min_docs: int = 20):
    """HDP tự chọn số chủ đề. Chỉ giữ chủ đề là chủ đề chính của >= min_docs bài."""
    from gensim.models import HdpModel
    hdp = HdpModel(corpus, id2word=dictionary, random_state=seed)
    M = _to_matrix(hdp[corpus], hdp.get_topics().shape[0], len(corpus))
    keep = [t for t, n in enumerate(np.bincount(M.argmax(axis=1), minlength=M.shape[1])) if n >= min_docs]
    top = [[w for w, _ in hdp.show_topic(t, topn=TOP_N)] for t in keep]
    return top, normalize(M[:, keep] + 1e-12, norm="l1")


def run_nmf(X_tfidf, feature_names, k: int, seed: int):
    model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=400)
    W = model.fit_transform(X_tfidf)
    unigram = np.array([" " not in f for f in feature_names])
    top = [[feature_names[j] for j in np.argsort(comp)[::-1] if unigram[j]][:TOP_N] for comp in model.components_]
    return top, normalize(W + 1e-12, norm="l1"), model


def run_bertopic(texts: list[str], embeddings: np.ndarray, cfg: dict, seed: int):
    """BERTopic trên vector có sẵn (SBERT, Doc2Vec hoặc TF-IDF đã rút gọn bằng dense).
    texts = text_clean (đã tách từ) để từ khóa là từ đơn có trong từ điển.
    Trả về (top_words, labels, probs): labels = -1 là nhiễu, probs N x K mỗi hàng tổng = 1 (cho nhãn mờ)."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP
    u = cfg["models"]["umap"]
    # Từ vựng lọc theo số BÀI chứa từ (>= 5 bài, <= 50% số bài), giống LDA/NMF, để so công bằng.
    # Không dùng min_df/max_df của CountVectorizer: BERTopic áp chúng lên văn bản đã gộp theo chủ đề, không phải theo bài.
    doc_freq = Counter(w for t in texts for w in set(t.split()))
    vocabulary = sorted(w for w, c in doc_freq.items() if 5 <= c <= 0.5 * len(texts))
    model = BERTopic(
        language="vietnamese",   # mặc định "english" xóa mọi ký tự ngoài A-Za-z0-9: mất dấu và dấu "_" của từ ghép
        umap_model=UMAP(n_components=u["n_components"], n_neighbors=u["n_neighbors"], min_dist=0.0,
                        metric="cosine", random_state=seed),
        hdbscan_model=HDBSCAN(min_cluster_size=cfg["models"]["bertopic"]["min_topic_size"], prediction_data=True),
        vectorizer_model=CountVectorizer(token_pattern=r"\S+", lowercase=False, vocabulary=vocabulary),
        top_n_words=TOP_N,
        calculate_probabilities=True,
    )
    labels, probs = model.fit_transform(texts, embeddings)
    top = [[w for w, _ in model.get_topic(t)] for t in sorted(set(labels) - {-1})]
    return top, np.asarray(labels), normalize(probs + 1e-12, norm="l1")
