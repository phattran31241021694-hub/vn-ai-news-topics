import numpy as np
import pandas as pd

from src import evaluate as E
from src.categories import map_categories


def _two_blobs():
    X = np.array([[1, 0.0], [0.9, 0.1], [0, 1.0], [0.1, 0.9]])
    return X, np.array([0, 0, 1, 1])


def test_compactness_and_separation_cosine():
    X, lab = _two_blobs()
    s = E.internal_scores(X, lab)
    assert 0 <= s["compactness_cos"] < 0.05          # mỗi bài gần tâm cụm
    assert s["separation_cos"] > 0.8                  # hai tâm gần vuông góc
    assert "seconds" not in s


def test_noise_ignored_in_geometry():
    X, lab = _two_blobs()
    X2 = np.vstack([X, [[0.7, 0.7]]])
    s = E.internal_scores(X2, np.append(lab, -1))
    assert s["noise_ratio"] == 0.2 and s["n_clusters"] == 2


def test_external_skips_noise_and_missing():
    lab = np.array([0, 0, 1, 1, -1, 1])
    ref = np.array(["a", "a", "b", "b", "a", None], dtype=object)
    r = E.external(lab, ref)
    assert r["nmi"] == 1.0 and r["ari"] == 1.0


def test_map_categories_groups_and_drops_small(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("category,group\nCông nghệ,Công nghệ\nKhoa học công nghệ,Công nghệ\nKinh tế,Kinh tế\n", encoding="utf-8")
    cat = pd.Series(["Công nghệ", "Khoa học công nghệ", "Kinh tế", "", "Lạ"])
    out = map_categories(cat, m, min_docs=2)
    assert out.tolist() == ["Công nghệ", "Công nghệ", None, None, None]
