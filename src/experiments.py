"""Phần dùng chung cho bước chọn k (src/select_k.py) và so sánh mô hình (src/compare_models.py).

Cách chấm (giống nhau cho mọi mô hình, hàm trong src/evaluate.py):
  - n_clusters, noise_ratio (% bài nhiễu), largest_cluster_share (cụm lớn nhất), silhouette_cos, compactness_cos,
    separation_cos: hình học cụm theo khoảng cách cosine (không dùng Euclide).
    Mọi mô hình trên cùng một biểu diễn được chấm trong CÙNG một không gian (TF-IDF: bản LSA 200 chiều,
    vì Agglomerative/HDBSCAN chạy trên đó) -> chỉ so được giữa các mô hình cùng biểu diễn.
    Mô hình chủ đề (LDA, LSI, HDP, NMF) lấy chủ đề chính của mỗi bài làm nhãn, chấm trong không gian TF-IDF (LSA).
  - c_v, c_npmi: coherence của 10 từ đứng đầu mỗi chủ đề/cụm (cụm: lấy bằng c-TF-IDF), cùng từ điển,
    cùng tập văn bản -> so được giữa MỌI mô hình.
  - nmi, ari: độ khớp với chuyên mục có sẵn của báo (gộp bằng configs/category_mapping.csv, src/categories.py),
    chỉ trên bài có chuyên mục (VTV, VnExpress; GenK không ghi chuyên mục), bỏ điểm nhiễu.
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import clustering as C
from src import evaluate as E
from src import topic_models as T
from src.categories import reference_labels
from src.config import MODELS, TABLES
from src.evaluate import CTfidf
from src.features import available_representations, load_articles, load_representation

K_BEST_FILE = TABLES / "k_best.json"   # src/select_k.py ghi, src/compare_models.py đọc


def k_best(cfg: dict) -> int:
    """k dùng cho mô hình cuối: config ghi số cụ thể thì dùng số đó; ghi "auto" thì lấy k do select_k vừa chọn."""
    k = cfg["models"]["k_best"]
    if k != "auto":
        return int(k)
    if not K_BEST_FILE.exists():
        raise SystemExit("Chưa có results/tables/k_best.json: chạy bước chọn k trước (python -m src.select_k).")
    return int(json.loads(K_BEST_FILE.read_text(encoding="utf-8"))["k_best"])


class Context:
    """Dữ liệu dùng chung, đọc một lần; gom các dòng kết quả vào self.rows."""

    def __init__(self, cfg, skip=()):
        self.cfg = cfg
        self.seed = cfg["seed"]
        if "tfidf" not in available_representations():
            raise SystemExit("Chưa có data/X_tfidf.npz. Chạy bước 2 trước: python -m src.features "
                             "(cần cả TF-IDF vì mô hình chủ đề được chấm trong không gian TF-IDF).")
        df = load_articles()
        self.texts_clean = df["text_clean"].tolist()
        self.reference = reference_labels(df, cfg).values   # chuyên mục đã gộp, chỉ để tính NMI/ARI
        self.tokens = [t.split() for t in self.texts_clean]
        self.reps = {n: load_representation(n) for n in available_representations() if n not in skip}
        self.dense = {n: C.dense(X, self.seed) for n, X in self.reps.items()}
        self.scorer = E.CoherenceScorer(self.tokens)
        self.ctfidf = CTfidf(self.texts_clean)
        self.dictionary, self.corpus = T.bow_corpus(self.tokens)
        self.feature_names = joblib.load(MODELS / "tfidf_vectorizer.joblib").get_feature_names_out()
        self.rows = []
        print(f"{len(self.tokens)} bài; biểu diễn có sẵn: {list(self.reps)}")

    def score(self, rep, model, k, labels, top_words=None, **extra):
        """Chấm một kết quả và thêm vào self.rows. Trả về top_words (cụm: lấy bằng c-TF-IDF nếu không truyền).
        Hình học cụm đo trong không gian của rep; rep = "bow" (LDA, HDP) đo trong không gian TF-IDF."""
        if top_words is None:
            top_words = [[w for w, _ in ws] for ws in self.ctfidf.top_words(labels).values()]
        space = self.dense.get(rep, self.dense["tfidf"])
        r = {"representation": rep, "model": model, "k": k, **E.internal_scores(space, labels),
             **self.scorer.both(top_words), **E.external(labels, self.reference), **extra}
        print("   ", {key: (round(v, 3) if isinstance(v, float) else v) for key, v in r.items()})
        self.rows.append(r)
        return top_words

    def save_table(self, name: str) -> pd.DataFrame:
        TABLES.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.rows)
        df.to_csv(TABLES / name, index=False, encoding="utf-8-sig")
        print(f"\nĐã lưu {TABLES / name}")
        return df


def save_model(name, labels, top_words, doc_topic=None):
    MODELS.mkdir(parents=True, exist_ok=True)
    np.save(MODELS / f"labels_{name}.npy", np.asarray(labels))
    if doc_topic is not None:
        np.save(MODELS / f"doc_topic_{name}.npy", doc_topic)
    with open(MODELS / f"top_words_{name}.json", "w", encoding="utf-8") as f:
        json.dump(top_words, f, ensure_ascii=False, indent=1)


def save_nmf(top_words, M, model) -> None:
    save_model("nmf", M.argmax(1), top_words, M)
    joblib.dump(model, MODELS / "nmf.joblib")   # app dùng để dự đoán chủ đề cho bài mới


METRICS = ["n_clusters", "noise_ratio", "largest_cluster_share", "silhouette_cos", "compactness_cos",
           "separation_cos", "c_v", "c_npmi", "nmi", "ari"]


def summarize_runs(df: pd.DataFrame) -> None:
    """comparison_all_runs -> comparison.csv: trung bình và độ lệch chuẩn qua các seed của mỗi (biểu diễn, mô hình)."""
    summary = df.groupby(["representation", "model"], sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{a}" for m, a in summary.columns]
    summary = summary.dropna(axis=1, how="all").round(4).reset_index()
    summary.to_csv(TABLES / "comparison.csv", index=False, encoding="utf-8-sig")
    print("\n" + summary.to_string(index=False))
    print(f"\nĐã lưu {TABLES / 'comparison.csv'} (trung bình ± độ lệch qua các seed)")
