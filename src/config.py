"""Đọc cấu hình chung và khai báo đường dẫn. Mọi module import từ đây."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"                         # mọi file dữ liệu (.csv, .npy) nằm ở đây
RAW_CSV = DATA / "articles_raw.csv.gz"       # dữ liệu gốc (nén; pandas đọc và ghi thẳng file .gz)
CLEAN_CSV = DATA / "articles_clean.csv.gz"   # dữ liệu đã tiền xử lý (bước 1)
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
MODELS = ROOT / "results" / "models"
REPRESENTATIONS = ["tfidf", "doc2vec", "sbert"]


def load_config(path: Path = ROOT / "configs" / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
