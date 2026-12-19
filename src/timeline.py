"""Nội dung theo thời gian: mỗi quý báo chủ yếu nói về gì. PHẦN CỦA QUÂN (xem HUONG_DAN_Quan.md).

    python -m src.timeline              # chạy sau python -m src.labeling
    python -m src.timeline --no-gemini  # không gọi Gemini tóm tắt

Đầu vào có sẵn: data/articles_clean.csv, results/models/doc_topic_nmf.npy, results/tables/topics.csv,
                configs/config.yaml mục timeline.
Đầu ra bắt buộc (app đọc):
  results/tables/timeline.md           mỗi quý một mục; dòng đầu là tiêu đề "# ..." (app bỏ dòng này)
  results/figures/timeline_overall.png
Đầu ra nên có: results/tables/timeline_quarter.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.config import FIGURES, MODELS, ROOT, TABLES, load_config
from src.evaluate import CTfidf
from src.features import load_articles
from src.labeling import extract_entities


def _month_to_period(months: pd.Series, period: str = "quarter") -> pd.Series:
    """Chuyển YYYY-MM -> quý (YYYYQ1..4) hoặc nửa năm (YYYYH1..2) theo config timeline.period."""
    dt = pd.to_datetime(months.astype(str).str.slice(0, 7), format="%Y-%m", errors="coerce")
    out = pd.Series(index=months.index, dtype=object)
    valid = dt.notna()
    if str(period).lower() == "half":
        out.loc[valid] = dt.loc[valid].apply(lambda d: f"{d.year}H{1 if d.month <= 6 else 2}")
    else:
        out.loc[valid] = dt.loc[valid].dt.to_period("Q").astype(str)
    return out


def _load_topic_names(n_topics: int) -> dict[int, str]:
    path = TABLES / "topics.csv"
    names = {t: f"Chủ đề {t:02d}" for t in range(n_topics)}
    if path.exists():
        tdf = pd.read_csv(path, encoding="utf-8-sig")
        if {"topic", "name"}.issubset(tdf.columns):
            for row in tdf.itertuples(index=False):
                t = int(row.topic)
                if 0 <= t < n_topics and pd.notna(row.name) and str(row.name).strip():
                    names[t] = str(row.name).strip()
    return names


def _pretty_word(word: str) -> str:
    return str(word).replace("_", " ").strip()


def _init_gemini_client(use_gemini: bool):
    if not use_gemini:
        return None
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[Cảnh báo] Chưa thiết lập GEMINI_API_KEY trong .env -> dùng tóm tắt mẫu theo thống kê.")
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception as e:
        print(f"[Cảnh báo] Không khởi tạo được google-genai ({e}) -> dùng tóm tắt mẫu theo thống kê.")
        return None


def _fallback_summary(
    period_label: str,
    n_docs: int,
    top_topics: list[tuple[int, str, float]],
    keywords: list[str],
) -> str:
    topic_txt = "; ".join(f"{name} ({share * 100:.1f}%)" for _, name, share in top_topics[:3])
    kw_txt = ", ".join(keywords[:6]) if keywords else "không có từ khóa nổi bật"
    return (
        f"Giai đoạn {period_label} ghi nhận {n_docs} bài báo về AI, tập trung chủ yếu vào các chủ đề: {topic_txt}. "
        f"Các từ khóa đặc trưng nổi bật gồm: {kw_txt}."
    )


def _summarize_period_with_gemini(
    client,
    model_name: str,
    period_label: str,
    n_docs: int,
    top_topics: list[tuple[int, str, float]],
    keywords: list[str],
    entities: list[str],
    sample_titles: list[str],
) -> str | None:
    from google.genai import types

    topics_str = "\n".join(f"- {name}: {share * 100:.1f}%" for _, name, share in top_topics)
    titles_str = "\n".join(f"- {t}" for t in sample_titles)
    prompt = (
        "Bạn là biên tập viên tổng hợp xu hướng công nghệ và trí tuệ nhân tạo tại Việt Nam.\n"
        f"Dưới đây là dữ liệu báo chí AI tiếng Việt trong giai đoạn {period_label} ({n_docs} bài):\n\n"
        f"Top chủ đề chiếm tỷ trọng cao:\n{topics_str}\n\n"
        f"Từ khóa đặc trưng (c-TF-IDF): {', '.join(keywords[:12])}\n"
        f"Thực thể / tổ chức nổi bật: {', '.join(entities[:8]) if entities else 'Không rõ'}\n"
        f"Một số tiêu đề bài báo tiêu biểu:\n{titles_str}\n\n"
        "Hãy viết một đoạn tóm tắt ngắn gọn (2 đến 3 câu tiếng Việt, văn phong báo cáo học thuật, không gạch đầu dòng, "
        "không mở đầu kiểu 'Trong quý này...') nêu rõ các sự kiện, sản phẩm hoặc xu hướng AI chính được báo chí quan tâm "
        "nhất trong giai đoạn này."
    )

    last_err = None
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.3),
            )
            text = (getattr(resp, "text", "") or "").strip()
            text = " ".join(text.splitlines()).strip()
            if text:
                return text
        except Exception as e:
            last_err = e
            time.sleep(3.0 * (attempt + 1))

    print(f"   [Gemini] Giai đoạn {period_label} lỗi ({last_err}), dùng tóm tắt dự phòng.")
    return None


def _pick_representative_titles(
    df_q: pd.DataFrame,
    M_q: np.ndarray,
    top_topic_ids: list[int],
    n_docs_per_topic: int,
) -> list[str]:
    """Chọn n_docs_per_topic bài tiêu biểu cho từng chủ đề trong top_topic_ids."""
    picked: list[str] = []
    seen: set[int] = set()
    per_topic = max(1, int(n_docs_per_topic))

    for t in top_topic_ids:
        order = np.argsort(-M_q[:, t], kind="stable")
        added = 0
        for pos in order:
            idx = int(pos)
            if idx in seen:
                continue
            title = str(df_q.iloc[idx].get("title", "")).strip()
            if title:
                seen.add(idx)
                picked.append(title)
                added += 1
            if added >= per_topic:
                break
    return picked


def _plot_timeline_overall(
    quarter_df: pd.DataFrame,
    share_by_q: pd.DataFrame,
    topic_names: dict[int, str],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    periods = quarter_df["quarter"].tolist()
    x = np.arange(len(periods))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.25]})

    dom_ids = quarter_df["top_topic_id"].tolist()
    unique_dom = sorted(set(dom_ids))
    cmap = plt.get_cmap("tab10" if len(unique_dom) <= 10 else "tab20")
    color_map = {tid: cmap(i % cmap.N) for i, tid in enumerate(unique_dom)}
    bar_colors = [color_map[tid] for tid in dom_ids]

    bars = ax1.bar(x, quarter_df["n_docs"], color=bar_colors, alpha=0.88, edgecolor="white", linewidth=0.6)
    for bar, n_val in zip(bars, quarter_df["n_docs"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(quarter_df["n_docs"].max() * 0.015, 0.5),
            f"{int(n_val)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color_map[tid], label=f"T{tid:02d}: {topic_names[tid][:30]}")
        for tid in unique_dom
    ]
    ax1.set_ylabel("Số bài báo")
    ax1.set_title("Tổng số bài báo AI theo giai đoạn (màu theo chủ đề dẫn đầu)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(handles=handles, title="Chủ đề dẫn đầu", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=False)

    mean_shares = share_by_q.mean(axis=0).sort_values(ascending=False)
    top_k = list(mean_shares.index[: min(5, len(mean_shares))])
    line_cmap = plt.get_cmap("tab10")
    for i, tid in enumerate(top_k):
        y = share_by_q[tid].to_numpy(dtype=float) * 100.0
        label = f"T{tid:02d}: {topic_names[tid][:30]}"
        ax2.plot(x, y, marker="o", linewidth=2.0, color=line_cmap(i % 10), label=label)

    ax2.set_xticks(x)
    ax2.set_xticklabels(periods, rotation=35, ha="right")
    ax2.set_ylabel("Tỷ trọng (%)")
    ax2.set_xlabel("Giai đoạn")
    ax2.set_title(f"Diễn biến tỷ trọng của {len(top_k)} chủ đề nổi bật nhất")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES / "timeline_overall.png", dpi=150)
    plt.close(fig)


def run(cfg: dict, use_gemini: bool = True) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    lbl_cfg = cfg.get("labeling") or {}
    tl_cfg = cfg.get("timeline") or {}

    final_model = str(lbl_cfg.get("final_model", "nmf"))
    period_kind = str(tl_cfg.get("period", "quarter"))
    n_top_topics = int(tl_cfg.get("n_top_topics", tl_cfg.get("top_topics", 3)))
    n_docs_per_topic = int(tl_cfg.get("n_docs_per_topic", 2))
    n_top_keywords = int(tl_cfg.get("top_keywords", tl_cfg.get("n_keywords", 10)))
    min_quarter_docs = int(tl_cfg.get("min_quarter_docs", 1))
    gemini_model = str(
        tl_cfg.get("gemini_model")
        or lbl_cfg.get("gemini_model")
        or lbl_cfg.get("model")
        or "gemini-3.5-flash"
    )
    sleep_sec = float(lbl_cfg.get("gemini_sleep_seconds", 6))

    doc_topic_path = MODELS / f"doc_topic_{final_model}.npy"
    if not doc_topic_path.exists():
        raise SystemExit(f"Không tìm thấy {doc_topic_path}. Hãy chạy bước compare_models trước.")

    df = load_articles()
    M = np.asarray(np.load(doc_topic_path), dtype=float)
    if M.shape[0] != len(df):
        raise ValueError(f"Số dòng {doc_topic_path} ({M.shape[0]}) không khớp articles_clean.csv ({len(df)}).")

    row_sums = M.sum(axis=1, keepdims=True)
    M = np.where(row_sums > 0, M / np.maximum(row_sums, 1e-12), 1.0 / M.shape[1])

    n_topics = M.shape[1]
    topic_names = _load_topic_names(n_topics)

    periods = _month_to_period(df["month"], period=period_kind)
    valid_mask = periods.notna().values
    df_v = df.loc[valid_mask].reset_index(drop=True)
    M_v = M[valid_mask]
    q_v = periods.loc[valid_mask].astype(str).reset_index(drop=True)

    q_counts = q_v.value_counts()
    valid_periods = sorted(q for q, cnt in q_counts.items() if cnt >= min_quarter_docs)
    if not valid_periods:
        valid_periods = sorted(q_counts.index.tolist())

    q_to_idx = {q: i for i, q in enumerate(valid_periods)}
    q_labels = np.array([q_to_idx.get(q, -1) for q in q_v], dtype=int)
    ctfidf = CTfidf(df_v["text_clean"].tolist())
    q_ctfidf = ctfidf.top_words(q_labels, top_n=n_top_keywords)

    client = _init_gemini_client(use_gemini=use_gemini)
    cache_path = TABLES / "gemini_timeline_cache.json"
    cache: dict[str, str] = {}
    if client is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}

    rows = []
    share_records = {}
    md_lines = ["# Dòng thời gian nội dung tin tức AI tiếng Việt theo quý", ""]

    print(f"Tổng hợp dòng thời gian cho {len(valid_periods)} giai đoạn (Gemini: {'bật' if client else 'tắt'})...")
    for idx_q, q in enumerate(valid_periods):
        q_idx = q_to_idx[q]
        mask = (q_v == q).values
        df_q = df_v.loc[mask].reset_index(drop=True)
        M_q = M_v[mask]
        n_q = len(df_q)

        mean_vec = M_q.mean(axis=0)
        mean_vec = mean_vec / np.maximum(mean_vec.sum(), 1e-12)
        share_records[q] = mean_vec

        order = np.argsort(-mean_vec, kind="stable")
        top_topic_ids = [int(t) for t in order[:n_top_topics]]
        top_topics = [(t, topic_names[t], float(mean_vec[t])) for t in top_topic_ids]

        keywords = [_pretty_word(w) for w, _ in q_ctfidf.get(q_idx, [])[:n_top_keywords]]
        entities = extract_entities(df_q, top_n=8)
        sample_titles = _pick_representative_titles(df_q, M_q, top_topic_ids, n_docs_per_topic=n_docs_per_topic)

        if client is not None:
            if q in cache and cache[q].strip():
                summary = cache[q].strip()
            else:
                summary = _summarize_period_with_gemini(
                    client, gemini_model, q, n_q, top_topics, keywords, entities, sample_titles
                )
                if summary:
                    cache[q] = summary
                    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                else:
                    summary = _fallback_summary(q, n_q, top_topics, keywords)
                if idx_q < len(valid_periods) - 1 and sleep_sec > 0:
                    time.sleep(sleep_sec)
        else:
            summary = _fallback_summary(q, n_q, top_topics, keywords)

        top_topics_str = "; ".join(f"T{t:02d}: {name} ({s * 100:.1f}%)" for t, name, s in top_topics)
        rows.append({
            "quarter": q,
            "n_docs": n_q,
            "top_topic_id": top_topics[0][0],
            "top_topic_name": top_topics[0][1],
            "top_topic_share": round(top_topics[0][2], 4),
            "top_topics": top_topics_str,
            "top_keywords": ", ".join(keywords),
            "entities": ", ".join(entities),
            "summary": summary,
        })

        md_lines.append(f"## {q} ({n_q} bài)")
        md_lines.append("")
        md_lines.append(summary)
        md_lines.append("")
        md_lines.append(f"- **Chủ đề nổi bật:** {top_topics_str}")
        md_lines.append(f"- **Từ khóa đặc trưng:** {', '.join(keywords) if keywords else 'Không có'}")
        md_lines.append(f"- **Thực thể tiêu biểu:** {', '.join(entities) if entities else 'Không có'}")
        if sample_titles:
            md_lines.append("- **Bài báo tiêu biểu:**")
            for title in sample_titles:
                md_lines.append(f"  - {title}")
        md_lines.append("")
        print(f"  {q} ({n_q:4d} bài) | Dẫn đầu: T{top_topics[0][0]:02d} ({top_topics[0][2] * 100:.1f}%)")

    quarter_df = pd.DataFrame(rows)
    quarter_df.to_csv(TABLES / "timeline_quarter.csv", index=False, encoding="utf-8-sig")
    (TABLES / "timeline.md").write_text("\n".join(md_lines), encoding="utf-8")

    share_by_q = pd.DataFrame.from_dict(share_records, orient="index", columns=list(range(n_topics)))
    _plot_timeline_overall(quarter_df, share_by_q, topic_names)

    print(f"\nĐã lưu dòng thời gian tại {TABLES / 'timeline.md'}, {TABLES / 'timeline_quarter.csv'} và {FIGURES / 'timeline_overall.png'}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gemini", action="store_true", help="không gọi Gemini tóm tắt từng quý")
    args = parser.parse_args()
    run(load_config(), use_gemini=not args.no_gemini)


if __name__ == "__main__":
    main()
