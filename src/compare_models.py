"""So sánh và đánh giá mọi mô hình ở k đã chọn. Người phụ trách: Phát.

    python -m src.compare_models

Mô hình: K-means, Agglomerative, HDBSCAN và BERTopic (hai mô hình sau giảm chiều bằng UMAP) trên từng biểu diễn
         (TF-IDF, Doc2Vec, SBERT); LDA, LSI, HDP, NMF (mô hình chủ đề, chỉ nhận ma trận đếm từ hoặc TF-IDF).
Cách chấm: xem src/experiments.py. K-means và LDA chạy 3 seed để báo độ ổn định.
Đầu ra:  results/tables/comparison_all_runs.csv (mỗi lần chạy một dòng), comparison.csv (trung bình ± độ lệch)
         results/models/labels_<tên>.npy, doc_topic_<tên>.npy (điểm thành viên, cho nhãn mờ), top_words_<tên>.json
         results/models/nmf.joblib (mô hình cuối, app dùng)
"""
import numpy as np

from src import clustering as C
from src import coherence_ctfidf, reference_labels
from src.clustering import membership_from_centroids
from src import topic_models as T
from src.config import load_config
from src.experiments import Context, k_best, save_model, save_nmf, summarize_runs


def clustering_models(ctx: Context, k: int) -> None:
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


def hdbscan_models(ctx: Context) -> None:
    import hdbscan
    cfg, seed = ctx.cfg, ctx.seed
    for rep, D in ctx.dense.items():
        print(f"\n[{rep}] HDBSCAN")
        X_umap = C.reduce_umap(D, cfg["models"]["umap"], seed)
        lab, clusterer = C.run_hdbscan(X_umap, cfg["models"]["hdbscan"]["min_cluster_size"])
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


def bertopic_models(ctx: Context) -> None:
    for rep, D in ctx.dense.items():
        print(f"\n[{rep}] BERTopic")
        top, lab, probs = T.run_bertopic(ctx.texts_clean, D, ctx.cfg, ctx.seed)
        ctx.score(rep, "bertopic", len(top), lab, top, seed=ctx.seed)
        save_model(f"{rep}_bertopic", lab, top, probs)


def main() -> None:
    cfg = load_config()
    ctx, k = Context(cfg), k_best(cfg)
    clustering_models(ctx, k)
    hdbscan_models(ctx)
    topic_models(ctx, k)
    bertopic_models(ctx)
    summarize_runs(ctx.save_table("comparison_all_runs.csv"))
    coherence_ctfidf.main()    # thêm c_v_ctfidf, c_npmi_ctfidf vào comparison.csv
    reference_labels.main()    # thêm nmi_300, ari_300, ami_300


if __name__ == "__main__":
    main()
