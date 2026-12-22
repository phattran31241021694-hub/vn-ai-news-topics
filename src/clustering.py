"""Nhánh phân cụm. Người phụ trách: Phát (K-means, Agglomerative), Trí (HDBSCAN).

Quy ước: mọi hàm nhận X (N x d, đã chuẩn hóa L2) và trả về mảng nhãn độ dài N. HDBSCAN trả -1 cho điểm nhiễu.

TF-IDF có ~100 nghìn chiều nên Agglomerative và HDBSCAN nhận bản rút gọn dense(X) (LSA 200 chiều,
chuẩn hóa lại L2) để chạy được; K-means chạy thẳng trên ma trận thưa. HDBSCAN chạy trên vector đã giảm chiều bằng UMAP.
"""
import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.evaluate import centroids


def dense(X, seed: int) -> np.ndarray:
    """Ma trận thưa -> LSA 200 chiều (chuẩn hóa L2); ma trận dày giữ nguyên."""
    if sparse.issparse(X):
        return normalize(TruncatedSVD(n_components=200, random_state=seed).fit_transform(X))
    return np.asarray(X)


def run_kmeans(X, k: int, seed: int) -> np.ndarray:
    # X đã chuẩn hóa L2 nên khoảng cách Euclid tương đương cosine: ||a-b||^2 = 2(1 - cos(a,b))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def agglomerative_tree(X_dense: np.ndarray, linkage_method: str):
    """Dựng cây phân cấp MỘT lần theo khoảng cách cosine; cắt ở nhiều k bằng cut_tree()."""
    return linkage(X_dense, method=linkage_method, metric="cosine")


def cut_tree(Z, k: int) -> np.ndarray:
    return fcluster(Z, t=k, criterion="maxclust") - 1


def reduce_umap(X: np.ndarray, umap_cfg: dict, seed: int) -> np.ndarray:
    """Giảm chiều UMAP theo cosine (đầu vào cho HDBSCAN). Người gọi giảm chiều một lần rồi dùng lại."""
    from umap import UMAP
    return UMAP(n_components=umap_cfg["n_components"], n_neighbors=umap_cfg["n_neighbors"],
                min_dist=0.0, metric="cosine", random_state=seed).fit_transform(np.ascontiguousarray(X))


def run_hdbscan(X_umap: np.ndarray, min_cluster_size: int):
    """HDBSCAN trên vector đã giảm chiều UMAP. Trả về (labels, clusterer); labels = -1 là điểm nhiễu.
    clusterer fit với prediction_data=True để compare_models lấy nhãn mờ (all_points_membership_vectors)."""
    import hdbscan
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, prediction_data=True)
    return clusterer.fit_predict(X_umap), clusterer


def membership_from_centroids(X, labels, temperature: float) -> np.ndarray:
    """Điểm thành viên mềm cho nhãn mờ (K-means, Agglomerative): softmax của độ tương đồng cosine tới các tâm cụm."""
    Xn = normalize(X)
    _, cents = centroids(Xn, labels)
    sims = np.asarray(Xn @ cents.T)
    z = (sims - sims.max(axis=1, keepdims=True)) / temperature
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
