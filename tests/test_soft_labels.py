import numpy as np

from src.soft_labels import assign_multi_labels, cooccurrence


def test_multi_labels_threshold_cap_and_keep_top():
    M = np.array([[0.5, 0.3, 0.2, 0.0],     # 3 chủ đề >= 0.2 nhưng tối đa 2 nhãn
                  [0.15, 0.1, 0.05, 0.7],   # chỉ chủ đề cao nhất đạt ngưỡng
                  [0.1, 0.1, 0.1, 0.12]])   # không chủ đề nào đạt ngưỡng: vẫn giữ chủ đề cao nhất
    assert assign_multi_labels(M, tau=0.2, max_labels=2) == [[0, 1], [3], [3]]


def test_cooccurrence_counts_pairs():
    C = cooccurrence([[0, 1], [1, 0, 2], [2]], n_topics=3)
    assert C.tolist() == [[0, 2, 1], [2, 0, 1], [1, 1, 0]]
