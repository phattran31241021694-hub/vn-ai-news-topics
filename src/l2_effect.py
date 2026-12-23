"""Ảnh hưởng của chuẩn hóa L2 tới K-means trên TF-IDF (Bảng 5.4 trong báo cáo). Người phụ trách: My.

Chạy: python -m src.l2_effect   (~30 giây, sau bước tiền xử lý)
Đầu vào: data/articles_clean.csv.gz
Đầu ra:  results/tables/l2_effect.csv

TF-IDF chưa chuẩn hóa có độ dài vector tăng theo số từ của bài, nên K-means gom bài theo độ dài thay vì nội dung.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import normalize

from src.config import TABLES, load_config
from src.features import load_articles

K, N_INIT = 15, 3


def main() -> None:
    cfg = load_config()
    c = cfg["features"]["tfidf"]
    df = load_articles()
    n_words = df["n_words"].astype(int)
    length_group = pd.qcut(n_words, 4, labels=False)   # bốn nhóm độ dài bài, số bài gần bằng nhau
    # cùng tham số với build_tfidf (src/features.py), chỉ khác norm=None
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=tuple(c["ngram_range"]),
                          min_df=c["min_df"], max_df=c["max_df"], sublinear_tf=True, norm=None)
    X = vec.fit_transform(df["text_clean"])
    length = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    print(f"Tương quan giữa độ dài vector chưa chuẩn hóa và số từ: {np.corrcoef(length, n_words)[0, 1]:.2f}")

    rows = []
    for name, M in [("chưa chuẩn hóa", X), ("chuẩn hóa L2", normalize(X))]:
        labels = KMeans(n_clusters=K, n_init=N_INIT, random_state=cfg["seed"]).fit_predict(M)
        medians = n_words.groupby(labels).median()
        rows.append({"vector": name,
                     "largest_cluster_share": round(np.bincount(labels).max() / len(labels), 4),
                     "words_median_min": medians.min(), "words_median_max": medians.max(),
                     "nmi_length_group": round(normalized_mutual_info_score(length_group, labels), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "l2_effect.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
