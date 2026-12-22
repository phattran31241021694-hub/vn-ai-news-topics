"""Chọn số cụm k và tham số HDBSCAN. Người phụ trách: Phát.

    python -m src.select_k

Đầu vào: vector trong data/ (bước features, gồm cả X_sbert.npy) và data/articles_clean.csv.gz.
Đầu ra:  results/tables/sweep_k.csv, results/figures/sweep_k.png  (quét k cho K-means, Agglomerative, LDA, LSI, NMF)
         results/tables/k_best.json                               (k được chọn, bước so sánh mô hình đọc file này)
         results/tables/hdbscan_params.csv                        (HDBSCAN trên SBERT với từng min_cluster_size)

Cách chọn k: C_v thường tăng dần theo k nên không lấy k lớn nhất. Lấy k NHỎ NHẤT có C_v trung bình
(qua mọi mô hình trên TF-IDF, Doc2Vec, BoW; không tính SBERT) cách đỉnh dưới 0,01: thêm cụm không làm chủ đề rõ hơn đáng kể, mà ít cụm thì dễ đặt tên hơn.
"""
import json

import pandas as pd

from src import clustering as C
from src import topic_models as T
from src.config import FIGURES, load_config
from src.experiments import K_BEST_FILE, Context


def sweep_k(ctx: Context) -> pd.DataFrame:
    cfg, ks = ctx.cfg, ctx.cfg["models"]["k_sweep"]
    for rep, X in ctx.reps.items():
        Z = C.agglomerative_tree(ctx.dense[rep], cfg["models"]["agglomerative"]["linkage"])
        for k in ks:
            print(f"[{rep}] k={k}")
            ctx.score(rep, "kmeans", k, C.run_kmeans(X, k, ctx.seed))
            ctx.score(rep, "agglomerative", k, C.cut_tree(Z, k))
    for k in ks:
        print(f"[topic models] k={k}")
        top, M = T.run_lda(ctx.dictionary, ctx.corpus, k, ctx.seed, passes=5)
        ctx.score("bow", "lda", k, M.argmax(1), top)
        top, M = T.run_lsi(ctx.dictionary, ctx.corpus, k, ctx.seed)
        ctx.score("tfidf", "lsi", k, M.argmax(1), top)
        top, M, _ = T.run_nmf(ctx.reps["tfidf"], ctx.feature_names, k, ctx.seed)
        ctx.score("tfidf", "nmf", k, M.argmax(1), top)
    return ctx.save_table("sweep_k.csv")


def choose_k(df: pd.DataFrame) -> int:
    # không tính các dòng SBERT: k giống nhau dù có hay chưa có vector SBERT (SBERT tính sau, trên Colab)
    best = df[df["representation"] != "sbert"].groupby("k")["c_v"].mean()
    print("C_v trung bình theo k:", best.round(3).to_dict())
    return int(best[best >= best.max() - 0.01].index.min())


def plot_sweep(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for (rep, model), g in df.groupby(["representation", "model"], sort=False):
        for ax, m in zip(axes, ["c_v", "c_npmi", "silhouette_cos"]):
            ax.plot(g["k"], g[m], marker="o", label=f"{model} ({rep})")
    for ax, title in zip(axes, ["Coherence C_v", "Coherence NPMI", "Silhouette (cosine)"]):
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "sweep_k.png", dpi=150)
    plt.close(fig)


def hdbscan_params(ctx: Context) -> None:
    """HDBSCAN không nhận k; chọn min_cluster_size trên SBERT, dùng chung cho mọi biểu diễn. UMAP giảm chiều một lần."""
    cfg = ctx.cfg
    ctx.rows = []   # bỏ các dòng sweep_k để hdbscan_params.csv chỉ chứa HDBSCAN
    X_umap = C.reduce_umap(ctx.dense["sbert"], cfg["models"]["umap"], ctx.seed)
    for m in cfg["models"]["hdbscan"]["min_cluster_size_sweep"]:
        print(f"[sbert] min_cluster_size={m}")
        lab, _ = C.run_hdbscan(X_umap, m)
        ctx.score("sbert", "hdbscan", int(lab.max() + 1), lab, min_cluster_size=m)
    ctx.save_table("hdbscan_params.csv")


def main() -> None:
    ctx = Context(load_config())
    df = sweep_k(ctx)
    plot_sweep(df)
    k = choose_k(df)
    K_BEST_FILE.write_text(json.dumps({"k_best": k}), encoding="utf-8")
    print(f"Chọn k = {k} (ghi vào {K_BEST_FILE})")
    hdbscan_params(ctx)


if __name__ == "__main__":
    main()
