"""Thước đo dùng chung cho MỌI mô hình. Người phụ trách: B.

Đã viết sẵn để cả nhóm chấm bằng cùng một hàm. Không sửa công thức khi chưa báo cả nhóm.
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import normalize


def centroids(X, labels):
    """(nhãn cụm tăng dần, tâm cụm đã chuẩn hóa L2); bỏ điểm nhiễu -1."""
    labels = np.asarray(labels)
    ks = np.unique(labels[labels != -1])
    return ks, normalize(np.vstack([np.asarray(X[labels == k].mean(axis=0)).ravel() for k in ks]))


def internal_scores(X, labels) -> dict:
    """Hình học cụm theo cosine trên X dày (N x d), bỏ điểm nhiễu (-1).
    compactness_cos: trung bình khoảng cách cosine từ mỗi bài tới tâm cụm của nó (thấp = cụm chặt).
    separation_cos: trung bình khoảng cách cosine giữa các cặp tâm cụm (cao = các cụm tách nhau).
    Dùng khoảng cách cosine thay cho Euclide theo yêu cầu đề bài."""
    labels = np.asarray(labels)
    keep = labels != -1
    X, labels = normalize(X[keep]), labels[keep]
    ks, cents = centroids(X, labels)
    sims = np.einsum("ij,ij->i", X, cents[np.searchsorted(ks, labels)])
    iu = np.triu_indices(len(cents), k=1)
    return {
        "silhouette_cos": float(silhouette_score(X, labels, metric="cosine", sample_size=5000, random_state=42)),
        "compactness_cos": float(np.mean(1 - sims)),
        "separation_cos": float(np.mean(1 - (cents @ cents.T)[iu])) if len(cents) > 1 else float("nan"),
        "noise_ratio": float(np.mean(~keep)),
        "n_clusters": len(ks),
        "largest_cluster_share": float(np.bincount(np.searchsorted(ks, labels)).max() / len(labels)),  # gần 1 = dồn hết vào một cụm
    }


def external(labels, reference) -> dict:
    """NMI, ARI so với chuyên mục có sẵn của báo (đã gộp, src/categories.py).
    Bỏ điểm nhiễu (-1) và bài không có chuyên mục (None). 1 = khớp hoàn toàn, ~0 = không liên quan."""
    labels, reference = np.asarray(labels), np.asarray(reference, dtype=object)
    keep = (labels != -1) & np.array([r is not None for r in reference])
    if keep.sum() < 2:
        return {"nmi": float("nan"), "ari": float("nan")}
    ref = reference[keep].astype(str)
    return {"nmi": float(normalized_mutual_info_score(ref, labels[keep])),
            "ari": float(adjusted_rand_score(ref, labels[keep]))}


class CoherenceScorer:
    """Tính coherence C_v và NPMI trên CÙNG một tập văn bản và từ điển cho mọi mô hình.
    Từ không có trong từ điển (ví dụ cụm hai từ) bị bỏ khỏi danh sách top từ trước khi tính."""

    def __init__(self, tokens: list[list[str]]):
        from gensim.corpora import Dictionary
        self.tokens = tokens
        self.dictionary = Dictionary(tokens)

    def score(self, top_words: list[list[str]], measure: str) -> float:
        from gensim.models import CoherenceModel
        topics = [[w for w in t if w in self.dictionary.token2id] for t in top_words]
        topics = [t for t in topics if len(t) >= 2]
        if not topics:
            return float("nan")
        cm = CoherenceModel(topics=topics, texts=self.tokens, dictionary=self.dictionary,
                            coherence=measure, processes=4)
        return float(cm.get_coherence())

    def both(self, top_words) -> dict:
        return {"c_v": self.score(top_words, "c_v"), "c_npmi": self.score(top_words, "c_npmi")}


class CTfidf:
    """c-TF-IDF (dùng để lấy từ khóa của từng cụm khi chấm coherence; phần đặt tên chủ đề cũng dùng được):
     gộp mọi bài trong một cụm thành MỘT văn bản rồi tính trọng số từ của cụm đó.
    W(t, c) = tf(t, c) * log(1 + A / f(t)), với tf chuẩn hóa theo độ dài cụm, A = số từ trung bình mỗi cụm,
    f(t) = tổng số lần t xuất hiện ở mọi cụm (công thức của BERTopic). Từ điển dựng một lần cho cả tập."""

    def __init__(self, texts_clean: list[str]):
        from sklearn.feature_extraction.text import CountVectorizer
        min_df = 5 if len(texts_clean) >= 100 else 1   # tập nhỏ (test) không lọc từ hiếm
        self.vec = CountVectorizer(token_pattern=r"\S+", lowercase=False, min_df=min_df, max_df=0.5)
        self.counts = self.vec.fit_transform(texts_clean)
        self.words = self.vec.get_feature_names_out()

    def top_words(self, labels, top_n: int = 10) -> dict:
        """{cụm: [(từ, trọng số), ...]} cho mọi cụm khác -1 (nhiễu)."""
        labels = np.asarray(labels)
        clusters = sorted(c for c in set(labels.tolist()) if c != -1)
        tf = np.vstack([np.asarray(self.counts[labels == c].sum(axis=0)).ravel() for c in clusters])
        tf_norm = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
        A = tf.sum() / len(clusters)
        idf = np.log(1 + A / np.maximum(tf.sum(axis=0), 1))
        W = tf_norm * idf
        out = {}
        for row, c in enumerate(clusters):
            order = np.argsort(W[row])[::-1][:top_n]
            out[c] = [(self.words[j], float(W[row, j])) for j in order]
        return out
