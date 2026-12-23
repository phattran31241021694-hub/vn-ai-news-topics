"""Ba cách biểu diễn văn bản. Người phụ trách: My (TF-IDF, Doc2Vec), Trí (SBERT).

Chạy:
    python -m src.features                 # TF-IDF + Doc2Vec (chạy được trên máy thường, ~2 phút)
    python -m src.features --sbert         # CHỈ tính SBERT (chạy một lần trên Google Colab có GPU, ~10 phút)

Đầu vào: data/articles_clean.csv.gz (cột text_clean cho TF-IDF/Doc2Vec, cột text cho SBERT)
Đầu ra (cùng thứ tự dòng với articles_clean.csv.gz, mọi vector đã chuẩn hóa L2):
    data/X_tfidf.npz      ma trận thưa N x V (unigram + bigram)
    data/X_doc2vec.npy    N x 200
    data/X_sbert.npy      N x 768
    results/models/tfidf_vectorizer.joblib  (bộ vector hóa TF-IDF, app dùng cho bài mới)

Mọi module khác chỉ đọc vector qua load_representation(), không tự vector hóa lại.
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import CLEAN_CSV, DATA, MODELS, load_config

FILES = {"tfidf": DATA / "X_tfidf.npz", "doc2vec": DATA / "X_doc2vec.npy", "sbert": DATA / "X_sbert.npy"}


def load_articles() -> pd.DataFrame:
    return pd.read_csv(CLEAN_CSV, encoding="utf-8-sig", keep_default_na=False)


def build_tfidf(texts: list[str], cfg: dict):
    c = cfg["features"]["tfidf"]
    # text_clean đã tách từ sẵn, các từ cách nhau bằng dấu cách: chỉ cần tách theo khoảng trắng
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=tuple(c["ngram_range"]),
                          min_df=c["min_df"], max_df=c["max_df"], sublinear_tf=True, norm="l2")
    X = vec.fit_transform(texts)
    joblib.dump(vec, MODELS / "tfidf_vectorizer.joblib")
    return X


def build_doc2vec(tokens: list[list[str]], cfg: dict) -> np.ndarray:
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    c = cfg["features"]["doc2vec"]
    docs = [TaggedDocument(t, [i]) for i, t in enumerate(tokens)]
    # workers=1 để kết quả lặp lại được đúng từng số với cùng seed
    model = Doc2Vec(docs, vector_size=c["vector_size"], dm=c["dm"], epochs=c["epochs"], min_count=5,
                    window=5, workers=1, seed=cfg["seed"])
    return normalize(np.vstack([model.dv[i] for i in range(len(tokens))]))


def build_sbert(texts: list[str], cfg: dict) -> np.ndarray:
    """Vector SBERT cho từng bài (texts = cột text, văn bản gốc), chạy trên Colab có GPU.
    SBERT chỉ đọc 256 token đầu mỗi đầu vào, nên bài được cắt thành các khúc chunk_words từ, mã hóa từng khúc
    rồi cộng lại và chuẩn hóa L2 (cùng hướng với trung bình các khúc).
    Model bkai vietnamese-bi-encoder dựa trên PhoBERT nên cần văn bản đã tách từ (nối bằng "_")."""
    from sentence_transformers import SentenceTransformer
    from underthesea import word_tokenize
    c = cfg["features"]["sbert"]
    model = SentenceTransformer(c["model_name"])
    model.max_seq_length = 256
    chunks, owner = [], []
    for i, t in enumerate(texts):
        words = word_tokenize(t, format="text").split()
        for j in range(0, max(len(words), 1), c["chunk_words"]):
            chunks.append(" ".join(words[j:j + c["chunk_words"]]))
            owner.append(i)
    print(f"SBERT: {len(texts)} bài -> {len(chunks)} khúc")
    E = model.encode(chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    out = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
    np.add.at(out, owner, E)
    return normalize(out)


def load_representation(name: str):
    """Đọc ma trận đã lưu. tfidf -> ma trận thưa; doc2vec, sbert -> numpy."""
    return sparse.load_npz(FILES[name]) if name == "tfidf" else np.load(FILES[name])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbert", action="store_true", help="chỉ tính SBERT (chạy trên Colab có GPU)")
    args = parser.parse_args()
    cfg = load_config()
    df = load_articles()
    if args.sbert:
        S = build_sbert(df["text"].tolist(), cfg)
        np.save(FILES["sbert"], S)
        print(f"SBERT: {S.shape}")
        return
    MODELS.mkdir(parents=True, exist_ok=True)
    X = build_tfidf(df["text_clean"].tolist(), cfg)
    sparse.save_npz(FILES["tfidf"], X)
    print(f"TF-IDF: {X.shape[0]} bài x {X.shape[1]} đặc trưng")
    D = build_doc2vec([t.split() for t in df["text_clean"]], cfg)
    np.save(FILES["doc2vec"], D)
    print(f"Doc2Vec: {D.shape}")


if __name__ == "__main__":
    main()
