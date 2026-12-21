"""Gán nhãn mờ: một bài có thể thuộc nhiều chủ đề. Người phụ trách: Quân.

Đầu vào là ma trận điểm thành viên M (N x K, mỗi hàng tổng = 1), ví dụ results/models/doc_topic_nmf.npy.
App gọi assign_multi_labels cho bài mới. (Điểm thành viên của K-means/Agglomerative: src.clustering.membership_from_centroids.)
"""
import numpy as np
import pandas as pd


def assign_multi_labels(M: np.ndarray, tau: float, max_labels: int) -> list[list[int]]:
    """Mỗi bài nhận mọi chủ đề có điểm >= tau (tối đa max_labels), luôn giữ chủ đề cao nhất, cao nhất đứng đầu."""
    out = []
    for row in np.asarray(M):
        order = np.argsort(row)[::-1][:max_labels]
        out.append([int(order[0])] + [int(j) for j in order[1:] if row[j] >= tau])
    return out


def label_count_by_tau(M: np.ndarray, max_labels: int, taus=(0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)) -> pd.DataFrame:
    """Tỷ lệ bài có 1, 2, ... max_labels nhãn theo từng ngưỡng tau (cho biểu đồ đổi tau)."""
    rows = []
    for t in taus:
        counts = np.array([len(x) for x in assign_multi_labels(M, t, max_labels)])
        rows.append({"tau": t, **{f"{n}_labels": float(np.mean(counts == n)) for n in range(1, max_labels + 1)}})
    return pd.DataFrame(rows)


def cooccurrence(multi_labels: list[list[int]], n_topics: int) -> np.ndarray:
    """Ma trận K x K: số bài cùng mang cặp chủ đề (i, j); đường chéo = 0."""
    B = np.zeros((len(multi_labels), n_topics), dtype=int)   # B[bài, chủ đề] = 1 nếu bài mang chủ đề đó
    for i, labs in enumerate(multi_labels):
        B[i, labs] = 1
    C = B.T @ B
    np.fill_diagonal(C, 0)
    return C
