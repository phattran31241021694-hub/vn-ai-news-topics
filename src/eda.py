"""Khám phá dữ liệu (EDA). Người phụ trách: My.   Chạy: python -m src.eda   (sau bước tiền xử lý)

Đầu ra:
  results/tables/eda_by_source.csv   số bài thô / sau làm sạch, độ dài bài, khoảng thời gian theo từng nguồn
  results/tables/eda_top_words.csv   30 từ (đã tách từ) xuất hiện ở nhiều bài nhất
  results/figures/eda_articles_by_month.png, eda_length.png, eda_top_words.png
"""
from collections import Counter

import pandas as pd

from src.config import FIGURES, RAW_CSV, TABLES
from src.features import load_articles


def run() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load_articles()
    raw = pd.read_csv(RAW_CSV, usecols=["source"])

    by_src = pd.DataFrame({
        "n_raw": raw["source"].value_counts(),
        "n_clean": df["source"].value_counts(),
        "words_median": df.groupby("source")["n_words"].median(),
        "first_month": df.groupby("source")["month"].min(),
        "last_month": df.groupby("source")["month"].max(),
    }).fillna(0)
    by_src.loc["TỔNG"] = [len(raw), len(df), df["n_words"].median(), df["month"].min(), df["month"].max()]
    by_src.to_csv(TABLES / "eda_by_source.csv", encoding="utf-8-sig")
    print(by_src.to_string())

    m = df.groupby(["month", "source"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 4))
    m.plot(ax=ax, marker=".")
    ax.set_title("Số bài theo tháng và nguồn")
    ax.set_xlabel("")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_articles_by_month.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for s, g in df.groupby("source"):
        if len(g) >= 50:
            ax.hist(g["n_words"].clip(upper=3000), bins=60, alpha=0.5, label=f"{s} ({len(g)})")
    ax.set_title("Độ dài bài (số chữ, cắt ở 3000)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_length.png", dpi=150)
    plt.close(fig)

    df_count = Counter()
    for t in df["text_clean"]:
        df_count.update(set(t.split()))
    top = pd.DataFrame(df_count.most_common(30), columns=["word", "n_docs"])
    top["share_docs"] = (top["n_docs"] / len(df)).round(3)
    top.to_csv(TABLES / "eda_top_words.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(top["word"].str.replace("_", " ")[::-1], top["share_docs"][::-1], color="#4C72B0")
    ax.set_title("30 từ có mặt ở nhiều bài nhất (tỷ lệ bài)")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_top_words.png", dpi=150)
    plt.close(fig)
    print(f"\nĐã lưu bảng và hình EDA vào {TABLES} và {FIGURES}")


if __name__ == "__main__":
    run()
