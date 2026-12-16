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
    """PHẦN CỦA TRÍ (xem HUONG_DAN_Tri.md). Vector SBERT cho từng bài, chạy trên Colab có GPU.

    Đầu vào: texts = cột text của data/articles_clean.csv (văn bản gốc, chưa tách từ), cfg = cả config
             (tham số ở features.sbert trong configs/config.yaml).
    Trả về:  ma trận numpy N x d, CÙNG THỨ TỰ với texts, mỗi hàng chuẩn hóa L2.
             main() bên dưới lưu kết quả thành data/X_sbert.npy; pipeline kiểm tra số dòng phải bằng số bài.
    """
    from sentence_transformers import SentenceTransformer

    c = cfg.get("features", {}).get("sbert") or {}
    name = c.get("model_name") or c.get("model") or "bkai-foundation-models/vietnamese-bi-encoder"
    model = SentenceTransformer(name, device=c.get("device"))   # device None: tự chọn GPU nếu có
    model.max_seq_length = c.get("max_seq_length", 256)

    chunks, owner, weight = [], [], []
    for i, text in enumerate(texts):
        for piece in split_chunks(text, c.get("chunk_words", 150), c.get("max_chunks", 8)):
            weight.append(max(len(piece.split()), 1))
            if c.get("word_segment", True):           # mô hình dựa trên PhoBERT cần tách từ trước
                from underthesea import word_tokenize
                piece = word_tokenize(piece, format="text")
            chunks.append(piece)
            owner.append(i)
    print(f"SBERT {name}: {len(texts)} bài, {len(chunks)} đoạn")
    E = model.encode(chunks, batch_size=c.get("batch_size", 64), show_progress_bar=True,
                     convert_to_numpy=True, normalize_embeddings=True)

    # vector của bài = trung bình các đoạn, trọng số theo số chữ của đoạn, rồi chuẩn hóa L2
    out = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
    np.add.at(out, np.asarray(owner), E * np.asarray(weight, dtype=np.float32)[:, None])
    return normalize(out)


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
