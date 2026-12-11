"""Gán nhãn mờ: một bài có thể thuộc nhiều chủ đề. PHẦN CỦA QUÂN (xem HUONG_DAN_Quan.md).

Đầu vào là ma trận điểm thành viên M (N x K, mỗi hàng tổng = 1), ví dụ results/models/doc_topic_nmf.npy.
App gọi assign_multi_labels để gán nhãn cho bài mới, nên giữ nguyên tên và kiểu của hàm này.
(Điểm thành viên cho K-means/Agglomerative nằm ở src.clustering.membership_from_centroids.)
"""
import numpy as np


def assign_multi_labels(M: np.ndarray, tau: float, max_labels: int) -> list[list[int]]:
    """Mỗi bài -> danh sách chỉ số chủ đề của bài (ngưỡng tau, tối đa max_labels nhãn, chủ đề cao nhất đứng đầu)."""
    raise NotImplementedError("Quân chưa viết assign_multi_labels (src/soft_labels.py)")
