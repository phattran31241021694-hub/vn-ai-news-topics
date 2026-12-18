"""Gán nhãn mờ: một bài có thể thuộc nhiều chủ đề. PHẦN CỦA QUÂN (xem HUONG_DAN_Quan.md).

Đầu vào là ma trận điểm thành viên M (N x K, mỗi hàng tổng = 1), ví dụ results/models/doc_topic_nmf.npy.
App gọi assign_multi_labels để gán nhãn cho bài mới, nên giữ nguyên tên và kiểu của hàm này.
(Điểm thành viên cho K-means/Agglomerative nằm ở src.clustering.membership_from_centroids.)
"""
from itertools import combinations

import numpy as np
import pandas as pd


def assign_multi_labels(M: np.ndarray, tau: float, max_labels: int) -> list[list[int]]:
    """Mỗi bài -> danh sách chỉ số chủ đề của bài (ngưỡng tau, tối đa max_labels nhãn, chủ đề cao nhất đứng đầu)."""
     arr = np.asarray(M, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"M phải là ma trận 2 chiều (N x K) với K >= 1, nhận shape={arr.shape}")

    cap = max(1, int(max_labels))
    results: list[list[int]] = []
    for row in arr:
        order = np.argsort(-row, kind="stable")
        picked = [int(idx) for idx in order if row[idx] >= tau][:cap]
        if not picked:
            picked = [int(order[0])]
        results.append(picked)
    return results


def sweep_tau(M: np.ndarray, taus: list[float], max_labels: int) -> pd.DataFrame:
    """Khảo sát độ nhạy theo ngưỡng tau (dùng cho bảng soft_label_tau.csv và mục 5.5 báo cáo)."""
    arr = np.asarray(M, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_docs = arr.shape[0]
    cap = max(1, int(max_labels))

    rows = []
    for tau in taus:
        labels = assign_multi_labels(arr, tau=float(tau), max_labels=cap)
        lengths = np.array([len(lab) for lab in labels], dtype=int)
        coverage = np.array([arr[i, lab].sum() for i, lab in enumerate(labels)], dtype=float)
        below_tau = np.sum(arr.max(axis=1) < tau)
        rows.append({
            "tau": round(float(tau), 4),
            "avg_labels": round(float(lengths.mean()), 4),
            "pct_single": round(float(np.mean(lengths == 1) * 100), 2),
            "pct_multi": round(float(np.mean(lengths >= 2) * 100), 2),
            "pct_max_labels": round(float(np.mean(lengths == cap) * 100), 2),
            "pct_fallback_below_tau": round(float(below_tau / n_docs * 100), 2) if n_docs else 0.0,
            "mean_score_coverage": round(float(coverage.mean()), 4),
        })
    return pd.DataFrame(rows)


def topic_cooccurrence(multi_labels: list[list[int]], n_topics: int) -> np.ndarray:
    """Ma trận đồng xuất hiện K x K giữa các chủ đề trong nhãn mờ.

    Đường chéo (i, i) = tổng số bài có chủ đề i; phần tử (i, j) với i != j = số bài mang đồng thời cả i và j.
    """
    mat = np.zeros((n_topics, n_topics), dtype=int)
    for labs in multi_labels:
        unique_labs = sorted(set(labs))
        for t in unique_labs:
            if 0 <= t < n_topics:
                mat[t, t] += 1
        for i, j in combinations(unique_labs, 2):
            if 0 <= i < n_topics and 0 <= j < n_topics:
                mat[i, j] += 1
                mat[j, i] += 1
    return mat
