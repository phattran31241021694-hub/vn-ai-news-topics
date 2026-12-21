"""Nội dung theo thời gian: mỗi quý báo chủ yếu nói về gì, dựa trên các bài thật. Người phụ trách: Quân.

    python -m src.timeline              # chạy sau python -m src.labeling
    python -m src.timeline --no-gemini  # không gọi Gemini: đủ bảng và hình, chỉ thiếu câu tóm tắt

Cách làm, cho mỗi quý:
  1. Tỷ trọng chủ đề = tổng điểm thành viên của các bài trong quý (topic_share của src/analysis.py).
  2. Lấy timeline.n_top_topics chủ đề có tỷ trọng lớn nhất.
  3. Với mỗi chủ đề đó, lấy timeline.n_docs_per_topic bài TRONG QUÝ có điểm với chủ đề cao nhất.
  4. Gemini viết 1-2 câu "quý này báo nói về gì", CHỈ dựa trên tiêu đề + sapo của các bài ở bước 3
     (không gửi từ khóa, để câu tóm tắt luôn kiểm tra lại được bằng bài thật).

Đầu ra (app đọc):
  results/tables/timeline.md (dòng đầu là tiêu đề "# ...", app bỏ dòng này), timeline_quarter.csv
  results/figures/timeline_overall.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import topic_share
from src.config import FIGURES, TABLES, load_config
from src.labeling import call_gemini, load_membership, topic_names


def quarter_of(months: pd.Series) -> pd.Series:
    """"2023-02" -> "2023Q1"."""
    return pd.Series(pd.PeriodIndex(months, freq="M").asfreq("Q").astype(str), index=months.index)


def quarter_highlights(M: np.ndarray, quarters: pd.Series, n_top: int, n_docs: int) -> list[dict]:
    """Mỗi quý: n_top chủ đề lớn nhất [(chủ đề, tỷ trọng)] và các bài tiêu biểu [(chủ đề, chỉ số bài)].
    Một bài đã được chọn cho chủ đề trước thì không chọn lại cho chủ đề sau."""
    out = []
    for q, row in topic_share(M, quarters).iterrows():
        idx = np.where(quarters.values == q)[0]
        top = row.sort_values(ascending=False).index[:n_top]
        chosen, taken = [], set()
        for t in top:
            ranked = idx[np.argsort(M[idx, t])[::-1]]   # bài trong quý, điểm với chủ đề t giảm dần
            pick = [int(i) for i in ranked if i not in taken][:n_docs]
            taken.update(pick)
            chosen += [(int(t), i) for i in pick]
        out.append({"quarter": q, "n_docs": len(idx), "topics": [(int(t), float(row[t])) for t in top],
                    "articles": chosen})
    return out


SUMMARY_PROMPT = """Bạn là biên tập viên mảng công nghệ. Dưới đây là các bài báo tiếng Việt tiêu biểu về trí tuệ nhân tạo
trong quý {quarter} (mỗi bài gồm tiêu đề và sapo):

{articles}

Viết 1 đến 2 câu tiếng Việt: quý này báo chủ yếu nói về gì. Chỉ dựa vào các bài trên; không thêm thông tin, con số
hay tên riêng không có trong các bài trên. Chỉ trả về đoạn văn."""


def summarize_quarter(quarter: str, articles: list[tuple[str, str]], cfg: dict) -> str:
    """1-2 câu tóm tắt một quý từ [(tiêu đề, sapo)]."""
    prompt = SUMMARY_PROMPT.format(quarter=quarter, articles="\n".join(f"- {t}: {s}" for t, s in articles))
    return call_gemini(prompt, cfg, json_mode=False).strip()


def build_timeline(df: pd.DataFrame, M: np.ndarray, names: dict, cfg: dict, use_gemini: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """(bảng timeline_quarter, danh sách quý chi tiết cho timeline.md)."""
    tc = cfg["timeline"]
    hl = quarter_highlights(M, quarter_of(df["month"]), tc["n_top_topics"], tc["n_docs_per_topic"])
    rows = []
    for h in hl:
        arts = [(str(df["title"].iloc[i]), str(df["sapo"].iloc[i])) for _, i in h["articles"]]
        h["summary"] = summarize_quarter(h["quarter"], arts, cfg) if use_gemini else ""
        rows.append({"quarter": h["quarter"], "n_docs": h["n_docs"],
                     "top_topics": "; ".join(f"{names.get(t, t)} ({s:.1%})" for t, s in h["topics"]),
                     "representative_articles": " || ".join(t for t, _ in arts), "summary": h["summary"]})
    return pd.DataFrame(rows), hl


def write_timeline_markdown(hl: list[dict], df: pd.DataFrame, names: dict, path: Path) -> None:
    """Mỗi quý một mục: chủ đề nổi bật, câu tóm tắt, bài tiêu biểu (tiêu đề in đậm, sapo bên dưới)."""
    lines = ["# Nội dung theo quý", ""]
    for h in hl:
        lines += [f"## {h['quarter']} ({h['n_docs']} bài)", "",
                  "**Chủ đề nổi bật:** " + "; ".join(f"{names.get(t, t)} ({s:.1%})" for t, s in h["topics"]), ""]
        if h["summary"]:
            lines += [f"**Tóm tắt:** {h['summary']}", ""]
        lines += ["**Bài tiêu biểu:**", ""]
        for t, i in h["articles"]:
            lines += [f"- **{df['title'].iloc[i]}** _({names.get(t, t)})_", f"  {df['sapo'].iloc[i]}"]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_overall(table: pd.DataFrame, path: Path) -> None:
    """Số bài theo quý; trên mỗi cột ghi tên chủ đề lớn nhất của quý."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(table))
    ax.bar(x, table["n_docs"], color="#4C72B0")
    ymax = table["n_docs"].max()
    for i, r in enumerate(table.itertuples()):
        top = r.top_topics.split("; ")[0].rsplit(" (", 1)[0]
        ax.text(i, r.n_docs + ymax * 0.02, top, ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x, table["quarter"], rotation=45)
    ax.set_ylim(0, ymax * 1.6)
    ax.set(ylabel="Số bài", title="Số bài theo quý và chủ đề lớn nhất của mỗi quý")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg: dict, use_gemini: bool = True) -> None:
    from src.features import load_articles
    df = load_articles()
    M = load_membership(cfg["labeling"]["final_model"], len(df))
    names = topic_names()
    table, hl = build_timeline(df, M, names, cfg, use_gemini)
    table.to_csv(TABLES / "timeline_quarter.csv", index=False, encoding="utf-8-sig")
    write_timeline_markdown(hl, df, names, TABLES / "timeline.md")
    plot_overall(table, FIGURES / "timeline_overall.png")
    for r in table.itertuples():
        print(f"  {r.quarter} ({r.n_docs} bài): {r.top_topics}")
    print(f"{(table['summary'] != '').sum()}/{len(table)} quý có tóm tắt. "
          f"Đã lưu timeline_quarter.csv, timeline.md trong {TABLES} và hình trong {FIGURES}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gemini", action="store_true", help="không gọi Gemini tóm tắt từng quý")
    run(load_config(), use_gemini=not parser.parse_args().no_gemini)


if __name__ == "__main__":
    main()
