"""Đo thời gian chạy từng mô hình: trung vị N_RUNS lần, từ lúc có vector đến lúc có nhãn.

    python -m src.measure_time      # khoảng 20 phút

Đầu ra: results/tables/run_time.csv (từng lần đo), cột seconds trong comparison.csv, results/figures/run_time.png.
agreement_ari: nhãn vừa chạy so với nhãn đã lưu (1 = giống hệt).
"""
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score

from src import clustering as C
from src import topic_models as T
from src.config import FIGURES, MODELS, REPRESENTATIONS, TABLES, load_config
from src.experiments import k_best
from src.features import build_doc2vec, load_articles, load_representation

N_RUNS = 3


def models(cfg: dict, k: int, reps: dict, texts: list[str], dictionary, corpus, feature_names) -> dict:
    """{(biểu diễn, mô hình): (tên file nhãn, hàm chạy trả về nhãn)}, cùng tham số với src/compare_models.py."""
    seed, m = cfg["seed"], cfg["models"]
    out = {}
    for rep, X in reps.items():
        out[rep, "kmeans"] = f"{rep}_kmeans", lambda X=X: C.run_kmeans(X, k, seed)
        out[rep, "agglomerative"] = f"{rep}_agglomerative", lambda X=X: C.cut_tree(
            C.agglomerative_tree(C.dense(X, seed), m["agglomerative"]["linkage"]), k)
        out[rep, "hdbscan"] = f"{rep}_hdbscan", lambda X=X: C.run_hdbscan(
            C.reduce_umap(C.dense(X, seed), m["umap"], seed), m["hdbscan"]["min_cluster_size"])[0]
        out[rep, "bertopic"] = f"{rep}_bertopic", lambda X=X: T.run_bertopic(texts, C.dense(X, seed), cfg, seed)[1]
    out["bow", "lda"] = "lda", lambda: T.run_lda(dictionary, corpus, k, seed)[1].argmax(1)
    out["tfidf", "lsi"] = "lsi", lambda: T.run_lsi(dictionary, corpus, k, seed)[1].argmax(1)
    out["bow", "hdp"] = "hdp", lambda: T.run_hdp(dictionary, corpus, seed)[1].argmax(1)
    out["tfidf", "nmf"] = "nmf", lambda: T.run_nmf(reps["tfidf"], feature_names, k, seed)[1].argmax(1)
    return out


def timed(f):
    t = time.perf_counter()
    result = f()
    return time.perf_counter() - t, result


def add_seconds(comparison: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Thêm cột seconds (trung vị) vào bảng so sánh, không đụng các cột khác."""
    sec = runs[runs["step"] == "model"].groupby(["representation", "model"])["seconds"].median().round(1)
    return comparison.drop(columns="seconds", errors="ignore").merge(
        sec.reset_index(), on=["representation", "model"], how="left", validate="one_to_one")


def plot_seconds(table: pd.DataFrame) -> None:
    """Biểu đồ thời gian chạy, nhóm theo mô hình, màu theo cách biểu diễn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"TF-IDF hoặc Bag-of-Words": "#2a6fbb", "Doc2Vec": "#e08a1e", "SBERT": "#3a9d6e"}
    legend_of = {"tfidf": "TF-IDF hoặc Bag-of-Words", "bow": "TF-IDF hoặc Bag-of-Words", "doc2vec": "Doc2Vec", "sbert": "SBERT"}
    names = {"kmeans": "K-means", "agglomerative": "Agglomerative", "hdbscan": "HDBSCAN", "bertopic": "BERTopic",
             "nmf": "NMF", "lda": "LDA", "lsi": "LSI", "hdp": "HDP"}
    fig, ax = plt.subplots(figsize=(8, 5.6))
    y, ticks = 0, []
    for model, name in names.items():
        rows = table[table["model"] == model]
        for rep, sec in zip(rows["representation"], rows["seconds"].astype(float)):
            ax.barh(y, sec, 0.82, color=colors[legend_of[rep]])
            ax.text(sec + 0.6, y, f"{sec:.1f}".replace(".", ","), va="center", fontsize=9)
            y += 1
        ticks.append(y - (len(rows) + 1) / 2)
        y += 0.7
    ax.set_yticks(ticks, list(names.values()))
    ax.invert_yaxis()
    ax.set_xlim(right=table["seconds"].astype(float).max() * 1.12)
    ax.set_xlabel("Thời gian chạy (giây)")
    ax.xaxis.grid(True, color="#ddd")
    ax.set_axisbelow(True)
    ax.tick_params(left=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], list(colors), loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "run_time.png", dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    texts = load_articles()["text_clean"].tolist()
    tokens = [t.split() for t in texts]
    rows = []

    def record(step, rep, model, run, sec, **extra):
        rows.append({"step": step, "representation": rep, "model": model, "run": run, "seconds": sec, **extra})
        print(f"{step:9} {rep:8} {model:14} lần {run}: {sec:7.1f} giây {extra or ''}", flush=True)

    c = cfg["features"]["tfidf"]
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=tuple(c["ngram_range"]),
                          min_df=c["min_df"], max_df=c["max_df"], sublinear_tf=True)   # như features.build_tfidf, không lưu file
    record("vectorize", "tfidf", "", 1, timed(lambda: vec.fit(texts).transform(texts))[0])
    record("vectorize", "doc2vec", "", 1, timed(lambda: build_doc2vec(tokens, cfg))[0])
    sec, (dictionary, corpus) = timed(lambda: T.bow_corpus(tokens))
    record("vectorize", "bow", "", 1, sec)

    reps = {n: load_representation(n) for n in REPRESENTATIONS}
    C.run_hdbscan(C.reduce_umap(reps["sbert"][:5000], cfg["models"]["umap"], cfg["seed"]), 20)  # biên dịch numba trước khi đo (UMAP đổi thuật toán từ 4096 bài)
    for (rep, model), (name, run) in models(cfg, k_best(cfg), reps, texts, dictionary, corpus,
                                            vec.get_feature_names_out()).items():
        saved = np.load(MODELS / f"labels_{name}.npy")
        for i in range(1, N_RUNS + 1):
            sec, labels = timed(run)
            record("model", rep, model, i, sec, agreement_ari=round(adjusted_rand_score(saved, labels), 3))

    runs = pd.DataFrame(rows)
    runs.round(3).to_csv(TABLES / "run_time.csv", index=False, encoding="utf-8-sig")
    path = TABLES / "comparison.csv"
    table = add_seconds(pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False), runs)
    table.to_csv(path, index=False, encoding="utf-8-sig")
    plot_seconds(table)
    print("\n" + table[["representation", "model", "seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()
