"""Ba cách biểu diễn văn bản. Người phụ trách: B (TF-IDF, Doc2Vec), Trí (SBERT).

Chạy:
    python -m src.features                 # TF-IDF + Doc2Vec (chạy được trên máy thường, ~2 phút)
    python -m src.features --sbert         # thêm SBERT (nên chạy trên Google Colab có GPU, ~10 phút)

Đầu vào: data/articles_clean.csv (cột text_clean cho TF-IDF/Doc2Vec, cột text cho SBERT)
Đầu ra (cùng thứ tự dòng với articles_clean.csv, mọi vector đã chuẩn hóa L2):
    data/X_tfidf.npz      ma trận thưa N x V (unigram + bigram)
    data/X_doc2vec.npy    N x 200
    data/X_sbert.npy      N x 768
    results/models/tfidf_vectorizer.joblib, results/models/doc2vec.model  (để app dùng lại)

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
    # Trên GitHub chỉ có bản nén articles_clean.csv.gz (bản gốc > 100 MB): dùng bản nén nếu chưa có file .csv
    path = CLEAN_CSV if CLEAN_CSV.exists() else CLEAN_CSV.with_name(CLEAN_CSV.name + ".gz")
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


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
    model.save(str(MODELS / "doc2vec.model"))
    return normalize(np.vstack([model.dv[i] for i in range(len(tokens))]))


def build_sbert(texts: list[str], cfg: dict) -> np.ndarray:
    """Vectorize từng bài bằng SBERT, gộp theo batch để hạn chế RAM/GPU.

    Thứ tự đầu ra luôn khớp với texts; mỗi hàng được chuẩn hóa L2.
    """
    from sentence_transformers import SentenceTransformer

    c = cfg.get("features", {}).get("sbert") or {}
    name = c.get("model_name") or c.get("model") or "bkai-foundation-models/vietnamese-bi-encoder"
    model = SentenceTransformer(name, device=c.get("device"))
    model.max_seq_length = c.get("max_seq_length", 256)

    chunk_words = int(c.get("chunk_words", 150))
    max_chunks = int(c.get("max_chunks", 8))
    batch_size = int(c.get("batch_size", 64))
    if chunk_words < 1 or max_chunks < 1 or batch_size < 1:
        raise ValueError("features.sbert chunk_words, max_chunks và batch_size phải lớn hơn 0")

    chunks: list[str] = []
    owners: list[int] = []
    weights: list[float] = []
    for i, text in enumerate(texts):
        for piece in split_chunks(text, chunk_words, max_chunks):
            # Giữ trọng số theo độ dài đoạn gốc, trước khi word segmentation gộp cụm bằng dấu "_".
            weights.append(max(len(piece.split()), 1))
            if c.get("word_segment", True):
                from underthesea import word_tokenize
                piece = word_tokenize(piece, format="text")
            chunks.append(piece)
            owners.append(i)

    print(f"SBERT {name}: {len(texts)} bài, {len(chunks)} đoạn")
    out = None
    owner_array = np.asarray(owners, dtype=np.int64)
    weight_array = np.asarray(weights, dtype=np.float32)
    # Encode theo lô và cộng dồn ngay, không giữ ma trận embedding của toàn bộ đoạn trong RAM.
    for begin in range(0, len(chunks), batch_size):
        stop = min(begin + batch_size, len(chunks))
        E = model.encode(chunks[begin:stop], batch_size=batch_size, show_progress_bar=(begin == 0),
                         convert_to_numpy=True, normalize_embeddings=True)
        E = np.asarray(E, dtype=np.float32)
        if E.ndim != 2 or not np.isfinite(E).all():
            raise ValueError("SBERT trả embedding sai định dạng hoặc chứa NaN/Inf")
        if out is None:
            out = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
        elif E.shape[1] != out.shape[1]:
            raise ValueError("SBERT trả embedding có số chiều không đồng nhất")
        np.add.at(out, owner_array[begin:stop], E * weight_array[begin:stop, None])

    if out is None:
        raise ValueError("Không có văn bản để tạo embedding SBERT")
    return normalize(out, norm="l2").astype(np.float32, copy=False)


def split_chunks(text: str, chunk_words: int, max_chunks: int) -> list[str]:
    """Cắt bài thành các đoạn liên tiếp chunk_words chữ (tối đa max_chunks đoạn, tính từ đầu bài).
    SBERT chỉ đọc max_seq_length token đầu của mỗi đầu vào, đưa cả bài vào thì phần lớn nội dung bị cắt mất."""
    words = str(text).split()
    pieces = [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)]
    return pieces[:max_chunks] or [""]


def load_representation(name: str):
    """Đọc ma trận đã lưu. tfidf -> ma trận thưa; doc2vec, sbert -> numpy."""
    return sparse.load_npz(FILES[name]) if name == "tfidf" else np.load(FILES[name])


def available_representations() -> list[str]:
    return [n for n, path in FILES.items() if path.exists()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbert", action="store_true", help="tính thêm SBERT (cần GPU cho nhanh)")
    parser.add_argument("--only-sbert", action="store_true", help="chỉ tính SBERT")
    args = parser.parse_args()
    cfg = load_config()
    df = load_articles()
    MODELS.mkdir(parents=True, exist_ok=True)
    if not args.only_sbert:
        X = build_tfidf(df["text_clean"].tolist(), cfg)
        sparse.save_npz(FILES["tfidf"], X)
        print(f"TF-IDF: {X.shape[0]} bài x {X.shape[1]} đặc trưng")
        D = build_doc2vec([t.split() for t in df["text_clean"]], cfg)
        np.save(FILES["doc2vec"], D)
        print(f"Doc2Vec: {D.shape}")
    if args.sbert or args.only_sbert:
        S = build_sbert(df["text"].tolist(), cfg)
        np.save(FILES["sbert"], S)
        print(f"SBERT: {S.shape}")


if __name__ == "__main__":
    main()
