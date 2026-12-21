"""Gộp chuyên mục của các báo về một bộ chung, làm nhãn tham chiếu để tính NMI/ARI (không dùng để huấn luyện).
Người phụ trách: Phát.

Bảng ánh xạ: configs/category_mapping.csv (cột category, group); sửa bảng này để đổi cách gộp.
Bài không có chuyên mục (GenK không ghi chuyên mục) hoặc chuyên mục không có trong bảng -> None (bị bỏ khi tính).
Nhóm có dưới evaluation.min_category_docs bài cũng bị bỏ, để vài nhóm rất nhỏ không làm lệch NMI/ARI.
"""
from pathlib import Path

import pandas as pd

from src.config import ROOT

MAPPING_CSV = ROOT / "configs" / "category_mapping.csv"


def map_categories(categories: pd.Series, mapping_csv: Path = MAPPING_CSV, min_docs: int = 30) -> pd.Series:
    m = pd.read_csv(mapping_csv, encoding="utf-8")
    table = dict(zip(m["category"].str.strip(), m["group"].str.strip()))
    groups = categories.fillna("").astype(str).str.strip().map(table)
    counts = groups.value_counts()
    small = set(counts[counts < min_docs].index)
    return pd.Series([None if pd.isna(g) or g in small else g for g in groups], index=categories.index, dtype=object)


def reference_labels(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Nhóm chuyên mục chung cho từng bài của df (cột category)."""
    return map_categories(df["category"], MAPPING_CSV, cfg.get("evaluation", {}).get("min_category_docs", 30))
