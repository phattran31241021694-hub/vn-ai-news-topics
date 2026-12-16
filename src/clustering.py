"""Nhánh phân cụm: K-means, Agglomerative (B), HDBSCAN (Trí).

Quy ước: mọi hàm nhận X (N x d, đã chuẩn hóa L2) và trả về mảng nhãn độ dài N. HDBSCAN trả -1 cho điểm nhiễu.

TF-IDF có ~100 nghìn chiều nên Agglomerative và HDBSCAN nhận bản rút gọn dense(X) (LSA 200 chiều,
chuẩn hóa lại L2) để chạy được; K-means chạy thẳng trên ma trận thưa.
"""
import hashlib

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


def run_hdbscan(X_dense: np.ndarray, min_cluster_size: int, umap_cfg: dict, seed: int,
                 hdbscan_cfg: dict | None = None):
    """PHẦN CỦA TRÍ (xem HUONG_DAN_Tri.md). Giảm chiều bằng UMAP rồi phân cụm bằng HDBSCAN.

    Đầu vào: X_dense (N x d, đã chuẩn hóa L2), min_cluster_size, umap_cfg = config models.umap, seed.
    Trả về:  (labels, clusterer)
             labels: mảng N số nguyên, -1 = điểm nhiễu
             clusterer: đối tượng hdbscan.HDBSCAN đã fit với prediction_data=True
                        (bước so sánh gọi hdbscan.all_points_membership_vectors(clusterer) để lấy nhãn mờ)
    """
    import hdbscan

    X_dense = np.asarray(X_dense)
    if X_dense.ndim != 2 or X_dense.shape[0] < 2 or X_dense.shape[1] < 1:
        raise ValueError("HDBSCAN cần ma trận X_dense hai chiều, có ít nhất 2 bài và 1 đặc trưng")
    if not np.isfinite(X_dense).all():
        raise ValueError("X_dense chứa NaN hoặc Inf")
    if int(min_cluster_size) < 2 or int(min_cluster_size) > X_dense.shape[0]:
        raise ValueError("min_cluster_size phải nằm trong [2, số bài]")
    from src.config import load_config
    h = hdbscan_cfg or load_config().get('models', {}).get('hdbscan') or {}
    Z = reduce_umap(X_dense, umap_cfg, seed)

    def fit(method: str):
        clusterer = hdbscan.HDBSCAN(min_cluster_size=int(min_cluster_size), min_samples=h.get("min_samples", 10),
                                    metric="euclidean", cluster_selection_method=method, prediction_data=True)
        return clusterer.fit_predict(Z), clusterer

    method = h.get("cluster_selection_method", "eom")
    labels, clusterer = fit(method)
    if labels.max() < 1 and method == "eom":   # dưới 2 cụm thì không chấm được: thử lại với "leaf"
        print("   [HDBSCAN] eom cho dưới 2 cụm, chuyển sang leaf")
        labels, clusterer = fit("leaf")
    return labels, clusterer


_UMAP_CACHE: dict = {}


def reduce_umap(X: np.ndarray, umap_cfg: dict, seed: int) -> np.ndarray:
    """UMAP theo khoảng cách cosine. Nhớ kết quả để khi thử nhiều min_cluster_size chỉ giảm chiều một lần."""
    from umap import UMAP

    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
        raise ValueError("UMAP cần ma trận hai chiều với ít nhất 3 bài")
    n_neighbors = int(umap_cfg.get("n_neighbors", 15))
    if n_neighbors < 2:
        raise ValueError("UMAP n_neighbors phải >= 2")
    params = dict(n_neighbors=min(n_neighbors, X.shape[0] - 1),
                  n_components=int(umap_cfg.get("n_components", 5)),
                  min_dist=float(umap_cfg.get("min_dist", 0.0)),
                  metric=umap_cfg.get("metric", "cosine"))
    X = np.ascontiguousarray(X)
    key = (hashlib.sha1(X.tobytes()).hexdigest(), X.shape, tuple(params.items()), seed)
    if key not in _UMAP_CACHE:
        _UMAP_CACHE[key] = UMAP(random_state=seed, **params).fit_transform(X)
    return _UMAP_CACHE[key]


def membership_from_centroids(X, labels, temperature: float) -> np.ndarray:
    """K-means, Agglomerative: điểm thành viên mềm cho nhãn mờ. Softmax của độ tương đồng cosine tới các tâm cụm (dùng cho K-means, Agglomerative)."""
    Xn = normalize(X)
    _, cents = centroids(Xn, labels)
    sims = np.asarray(Xn @ cents.T)
    z = (sims - sims.max(axis=1, keepdims=True)) / temperature
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
