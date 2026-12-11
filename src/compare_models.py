"""So sánh và đánh giá mọi mô hình ở k đã chọn. Người phụ trách: B (cụm, mô hình chủ đề);
Trí (nhánh SBERT, HDBSCAN, BERTopic).

    python -m src.compare_models
    python -m src.compare_models --truyen-thong   # chỉ mô hình truyền thống, bỏ SBERT, HDBSCAN, BERTopic

Mô hình: K-means, Agglomerative, HDBSCAN trên từng biểu diễn (TF-IDF, Doc2Vec, SBERT);
         LDA, LSI, HDP, NMF (mô hình chủ đề); BERTopic (cần SBERT và gói bertopic).
Cách chấm: xem src/experiments.py. K-means và LDA chạy 3 seed để báo độ ổn định.
Đầu ra:  results/tables/comparison_all_runs.csv (mỗi lần chạy một dòng), comparison.csv (trung bình ± độ lệch)
         results/models/labels_<tên>.npy, doc_topic_<tên>.npy (điểm thành viên, cho nhãn mờ), top_words_<tên>.json
         results/models/nmf.joblib (mô hình cuối, app dùng)
"""
import argparse
import importlib.util

import numpy as np

from src import clustering as C
from src.clustering import membership_from_centroids
from src import topic_models as T
from src.config import load_config
from src.experiments import Context, k_best, save_model, save_nmf, summarize_runs


def clustering_models(ctx: Context, k: int, with_hdbscan: bool = True) -> None:
    import hdbscan
    cfg, seed, temp = ctx.cfg, ctx.seed, ctx.cfg["soft_labels"]["kmeans_temperature"]
    for rep, X in ctx.reps.items():
        D = ctx.dense[rep]
        print(f"\n[{rep}] k={k}")
        for s in (seed, seed + 1, seed + 2):   # lưu bản seed gốc
            lab = C.run_kmeans(X, k, s)
            words = ctx.score(rep, "kmeans", k, lab, seed=s)
            if s == seed:
                save_model(f"{rep}_kmeans", lab, words, membership_from_centroids(D, lab, temp))

        lab = C.cut_tree(C.agglomerative_tree(D, cfg["models"]["agglomerative"]["linkage"]), k)
        words = ctx.score(rep, "agglomerative", k, lab, seed=seed)
        save_model(f"{rep}_agglomerative", lab, words, membership_from_centroids(D, lab, temp))

        if not with_hdbscan:
            continue
        try:
            lab, clusterer = C.run_hdbscan(D, cfg["models"]["hdbscan"]["min_cluster_size"], cfg["models"]["umap"], seed)
        except NotImplementedError as e:
            print(f"   [HDBSCAN] bỏ qua: {e}")
            continue
        words = ctx.score(rep, "hdbscan", int(lab.max() + 1), lab, seed=seed)
        soft = hdbscan.all_points_membership_vectors(clusterer)
        save_model(f"{rep}_hdbscan", lab, words, soft / np.maximum(soft.sum(1, keepdims=True), 1e-12))


def topic_models(ctx: Context, k: int) -> None:
    seed = ctx.seed
    print(f"\n[topic models] k={k}")
    for s in (seed, seed + 1, seed + 2):
        top, M = T.run_lda(ctx.dictionary, ctx.corpus, k, s)
        ctx.score("bow", "lda", k, M.argmax(1), top, seed=s)
        if s == seed:
            save_model("lda", M.argmax(1), top, M)
    top, M = T.run_lsi(ctx.dictionary, ctx.corpus, k, seed)
    ctx.score("tfidf", "lsi", k, M.argmax(1), top, seed=seed)
    save_model("lsi", M.argmax(1), top)   # không lưu doc_topic: trọng số LSI có dấu, không phải điểm thành viên
    top, M = T.run_hdp(ctx.dictionary, ctx.corpus, seed)
    ctx.score("bow", "hdp", M.shape[1], M.argmax(1), top, seed=seed)
    save_model("hdp", M.argmax(1), top, M)
    top, M, nmf_model = T.run_nmf(ctx.reps["tfidf"], ctx.feature_names, k, seed)
    ctx.score("tfidf", "nmf", k, M.argmax(1), top, seed=seed)
    save_nmf(top, M, nmf_model)


def bertopic(ctx: Context) -> None:
    if "sbert" not in ctx.reps:
        print("\n[BERTopic] bỏ qua: chưa có data/X_sbert.npy")
        return
    if importlib.util.find_spec("bertopic") is None:
        print("\n[BERTopic] bỏ qua: chưa cài gói bertopic (pip install bertopic)")
        return
    print("\n[BERTopic]")
    try:
        top, lab, probs = T.run_bertopic(ctx.texts_clean, ctx.reps["sbert"], ctx.cfg, ctx.seed)
    except NotImplementedError as e:
        print(f"   bỏ qua: {e}")
        return
    ctx.score("sbert", "bertopic", len(top), lab, top, seed=ctx.seed)
    save_model("bertopic", lab, top, probs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truyen-thong", action="store_true",
                        help="chỉ mô hình truyền thống: bỏ SBERT, HDBSCAN, BERTopic (phần học sâu của Trí)")
    only_classic = parser.parse_args().truyen_thong
    cfg = load_config()
    ctx, k = Context(cfg, skip=["sbert"] if only_classic else []), k_best(cfg)
    clustering_models(ctx, k, with_hdbscan=not only_classic)
    topic_models(ctx, k)
    if not only_classic:
        bertopic(ctx)
    summarize_runs(ctx.save_table("comparison_all_runs.csv"))


if __name__ == "__main__":
    main()
