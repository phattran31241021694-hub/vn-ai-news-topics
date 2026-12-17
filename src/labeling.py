"""Đặt tên và mô tả chủ đề, word cloud, nhãn mờ. PHẦN CỦA QUÂN (xem HUONG_DAN_Quan.md).

    python -m src.labeling              # gọi Gemini đặt tên (key trong .env)
    python -m src.labeling --no-gemini  # không gọi Gemini, tên tạm = vài từ khóa đầu (pipeline dùng khi chạy thử)

Đầu vào có sẵn:
  data/articles_clean.csv                 đọc bằng src.features.load_articles(); cột url, source, title, sapo,
                                          published_at, month, category, tags, text, text_clean, n_words
  results/models/doc_topic_nmf.npy        ma trận N x K điểm thành viên của mô hình cuối (labeling.final_model)
  src.evaluate.CTfidf                     từ khóa c-TF-IDF của từng cụm (dùng được, không bắt buộc)
  configs/config.yaml                     mục labeling, soft_labels

Đầu ra bắt buộc (app và các bước sau đọc các file này):
  results/tables/topics.csv       mỗi chủ đề một dòng, tối thiểu các cột:
                                  topic, name, description, n_docs, share, top_words, entities
  results/tables/doc_topics.csv   mỗi bài một dòng, cùng thứ tự articles_clean.csv, tối thiểu các cột:
                                  url, title, source, month, primary_topic, primary_score, topics
                                  (topics = các chủ đề của nhãn mờ, nối bằng ";")
  results/figures/wordclouds/topic_XX.png   word cloud từng chủ đề (XX = 00, 01, ...)
Đầu ra nên có cho báo cáo: topics_detail.md, soft_label_tau.csv/.png, topic_cooccurrence.csv/.png, wordclouds.png
"""
import argparse
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FIGURES, MODELS, ROOT, TABLES, load_config
from src.evaluate import CTfidf
from src.features import load_articles
from src.soft_labels import assign_multi_labels, sweep_tau, topic_cooccurrence


# Các từ tiếng Việt hay viết hoa đầu câu hoặc xuất hiện trong tiêu đề nhưng không phải thực thể riêng
_ENTITY_STOP = {
    "AI", "Trí Tuệ Nhân Tạo", "Công Nghệ", "Việt", "Thế Giới", "Người Dùng", "Doanh Nghiệp",
    "Chuyên Gia", "Hiện Nay", "Theo", "Trong", "Với", "Khi", "Nếu", "Những", "Nhiều", "Một",
    "Các", "Của", "Cho", "Tại", "Trên", "Dưới", "Về", "Từ", "Sau", "Trước", "Giữa", "Như",
    "Cách", "Điều", "Việc", "Đây", "Đó", "Hơn", "Bằng", "Không", "Chưa", "Đang", "Sẽ", "Đã",
    "Video", "Ảnh", "Tin", "Mới", "Lớn", "Nhất", "Cao", "Thấp", "Top", "CEO", "CTO",
}

_ENTITY_PATTERN = re.compile(
    r"\b(?:"
    r"[A-Z]{2,}(?:-[A-Z0-9]+)*"                                      # từ viết tắt: GPU, LLM, EU, FPT...
    r"|[A-Z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*"                           # CamelCase: ChatGPT, OpenAI, DeepSeek, iPhone...
    r"|[A-ZÀ-ỸĐ][a-zà-ỹđ0-9]+(?:\s+[A-ZÀ-ỸĐ][a-zà-ỹđ0-9]+){1,3}"     # cụm danh từ riêng 2-4 tiếng: Trung Quốc, Việt Nam...
    r"|[A-Z][a-z]{2,}(?:[0-9]+(?:\.[0-9]+)?)?"                       # thương hiệu 1 từ Latin: Google, Nvidia, Apple, Claude...
    r")\b"
)


def _find_vietnamese_font() -> str | None:
    """Tìm font hỗ trợ đầy đủ dấu tiếng Việt trên macOS, Windows và Linux."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    try:
        from matplotlib import font_manager
        return font_manager.findfont("DejaVu Sans")
    except Exception:
        return None


def _pretty_word(word: str) -> str:
    return str(word).replace("_", " ").strip()


def extract_entities(df_topic: pd.DataFrame, top_n: int = 8) -> list[str]:
    """Trích xuất thực thể / tên riêng / thương hiệu tiêu biểu trong các bài thuộc chủ đề."""
    counts: Counter = Counter()

    # Ưu tiên thẻ tags của tòa soạn nếu có
    if "tags" in df_topic.columns:
        for raw_tags in df_topic["tags"]:
            for tag in str(raw_tags or "").split(","):
                t = tag.strip()
                if 2 <= len(t) <= 35 and t not in _ENTITY_STOP and t.lower() not in {"ai", "trí tuệ nhân tạo"}:
                    counts[t] += 2

    # Kết hợp quét tên riêng / từ viết tắt trên tiêu đề và sapo
    titles = df_topic["title"].tolist() if "title" in df_topic.columns else []
    sapos = df_topic["sapo"].tolist() if "sapo" in df_topic.columns else [""] * len(titles)
    for title, sapo in zip(titles, sapos):
        # Bỏ chữ đầu câu để giảm bắt nhầm từ thường viết hoa
        text = f"{title}. {sapo}"
        for idx, match in enumerate(_ENTITY_PATTERN.finditer(text)):
            token = match.group(0).strip()
            if token in _ENTITY_STOP or len(token) < 2:
                continue
            # Nếu là 1 từ duy nhất ở ngay đầu chuỗi (vị trí 0) và không phải viết tắt/CamelCase thì bỏ qua
            if idx == 0 and match.start() == 0 and " " not in token and not any(c.isupper() for c in token[1:]):
                continue
            counts[token] += 1

    # Gộp biến thể hoa/thường theo dạng xuất hiện nhiều nhất
    merged: dict[str, tuple[str, int]] = {}
    for ent, cnt in counts.most_common():
        key = ent.lower()
        if key not in merged:
            merged[key] = (ent, cnt)
        else:
            best_form, total = merged[key]
            merged[key] = (best_form, total + cnt)

    ranked = sorted(merged.values(), key=lambda x: (-x[1], x[0]))
    return [ent for ent, _ in ranked[:top_n]]


def _fallback_label(topic_id: int, words: list[str]) -> dict:
    pretty = [_pretty_word(w) for w in words]
    short = ", ".join(pretty[:3]) if pretty else f"nhóm {topic_id:02d}"
    return {
        "name": f"Chủ đề {topic_id:02d}: {short}",
        "description": f"Nhóm bài báo tập trung vào các từ khóa: {', '.join(pretty[:8])}.",
    }


def _parse_json_response(raw_text: str) -> dict | None:
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict) and data.get("name"):
            return {
                "name": str(data["name"]).strip(),
                "description": str(data.get("description", "")).strip(),
            }
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                if isinstance(data, dict) and data.get("name"):
                    return {
                        "name": str(data["name"]).strip(),
                        "description": str(data.get("description", "")).strip(),
                    }
            except json.JSONDecodeError:
                return None
    return None


def _name_topic_with_gemini(
    client,
    model_name: str,
    topic_id: int,
    keywords: list[str],
    entities: list[str],
    sample_titles: list[str],
    sample_sapos: list[str],
) -> dict:
    from google.genai import types

    kw_str = ", ".join(_pretty_word(w) for w in keywords[:15])
    ent_str = ", ".join(entities[:8]) if entities else "Không rõ"
    samples = "\n".join(
        f"- {t}" + (f" | {s[:160]}" if s else "")
        for t, s in zip(sample_titles, sample_sapos)
    )
    prompt = (
        "Bạn là chuyên gia phân tích dữ liệu báo chí công nghệ tiếng Việt.\n"
        f"Dưới đây là thông tin của Chủ đề số {topic_id:02d} được rút ra từ mô hình chủ đề trên tin tức tiếng Việt về AI (2023-2026).\n\n"
        f"Từ khóa đặc trưng: {kw_str}\n"
        f"Thực thể / tổ chức nổi bật: {ent_str}\n"
        f"Các bài báo tiêu biểu:\n{samples}\n\n"
        "Hãy đặt tên ngắn gọn, rõ nghĩa bằng tiếng Việt (3 đến 7 từ, không đánh số đầu dòng) và viết mô tả ngắn gọn "
        "(1 đến 2 câu tiếng Việt, nêu rõ nội dung trọng tâm của chủ đề).\n"
        'Trả về DUY NHẤT một đối tượng JSON theo mẫu: {"name": "...", "description": "..."}'
    )

    last_err = None
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            parsed = _parse_json_response(getattr(resp, "text", ""))
            if parsed:
                return parsed
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))

    print(f"   [Gemini] Chủ đề {topic_id:02d} lỗi ({last_err}), dùng tên dự phòng.")
    return _fallback_label(topic_id, keywords)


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
        print("[Cảnh báo] Chưa thiết lập GEMINI_API_KEY trong .env -> dùng tên chủ đề từ từ khóa.")
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception as e:
        print(f"[Cảnh báo] Không khởi tạo được google-genai ({e}) -> dùng tên chủ đề từ từ khóa.")
        return None


def _plot_wordclouds(topic_word_freqs: dict[int, dict[str, float]], topic_names: dict[int, str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    wc_dir = FIGURES / "wordclouds"
    wc_dir.mkdir(parents=True, exist_ok=True)
    font_path = _find_vietnamese_font()
    topic_ids = sorted(topic_word_freqs.keys())

    generated_imgs = []
    for t in topic_ids:
        freqs = topic_word_freqs[t] or {f"topic {t:02d}": 1.0}
        wc = WordCloud(
            width=800,
            height=450,
            background_color="white",
            font_path=font_path,
            max_words=40,
            colormap="viridis",
            collocations=False,
            random_state=42,
        ).generate_from_frequencies(freqs)

        out_path = wc_dir / f"topic_{t:02d}.png"
        wc.to_file(str(out_path))
        generated_imgs.append((t, wc.to_array()))

    # Hình tổng hợp dạng lưới cho báo cáo (results/figures/wordclouds.png)
    n_topics = len(generated_imgs)
    ncols = min(3, max(1, n_topics))
    nrows = math.ceil(n_topics / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.3 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (t, img) in zip(axes_flat, generated_imgs):
        ax.imshow(img, interpolation="bilinear")
        title = topic_names.get(t, f"Chủ đề {t:02d}")
        if len(title) > 42:
            title = title[:39] + "..."
        ax.set_title(f"T{t:02d}: {title}", fontsize=10, fontweight="bold")
        ax.axis("off")

    for ax in axes_flat[n_topics:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(FIGURES / "wordclouds.png", dpi=150)
    plt.close(fig)


def _plot_tau_sweep(df_tau: pd.DataFrame, chosen_tau: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(df_tau["tau"], df_tau["avg_labels"], marker="o", color="#4C72B0", linewidth=2)
    ax1.axvline(chosen_tau, color="#C44E52", linestyle="--", label=f"τ chọn = {chosen_tau}")
    ax1.set_title("Số nhãn trung bình mỗi bài theo ngưỡng τ")
    ax1.set_xlabel("Ngưỡng τ")
    ax1.set_ylabel("Số nhãn trung bình")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(df_tau["tau"], df_tau["pct_multi"], marker="s", color="#55A868", linewidth=2, label="Bài đa nhãn (≥2)")
    ax2.plot(df_tau["tau"], df_tau["pct_fallback_below_tau"], marker="^", color="#DD8452", linewidth=2, label="Bài dưới ngưỡng (fallback)")
    ax2.axvline(chosen_tau, color="#C44E52", linestyle="--", label=f"τ chọn = {chosen_tau}")
    ax2.set_title("Tỷ lệ bài đa nhãn và fallback theo ngưỡng τ")
    ax2.set_xlabel("Ngưỡng τ")
    ax2.set_ylabel("Tỷ lệ (%)")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "soft_label_tau.png", dpi=150)
    plt.close(fig)


def _plot_cooccurrence(co_mat: np.ndarray, topic_names: dict[int, str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    n_topics = co_mat.shape[0]
    plot_mat = co_mat.copy()
    np.fill_diagonal(plot_mat, 0)  # ẩn đường chéo để làm nổi bật các cặp chủ đề giao nhau

    labels = [f"T{t:02d}: {topic_names[t][:22]}" for t in range(n_topics)]
    size = max(7.0, 0.65 * n_topics + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(
        plot_mat,
        annot=n_topics <= 20,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Ma trận đồng xuất hiện giữa các chủ đề (nhãn mờ, bỏ đường chéo)")
    plt.xticks(rotation=40, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "topic_cooccurrence.png", dpi=150)
    plt.close(fig)


def _write_topics_detail_md(
    topics_df: pd.DataFrame,
    df: pd.DataFrame,
    M: np.ndarray,
    n_samples: int = 5,
) -> None:
    lines = ["# Chi tiết các chủ đề\n"]
    for row in topics_df.itertuples(index=False):
        t = int(row.topic)
        lines.append(f"## T{t:02d} — {row.name}")
        lines.append(f"- **Mô tả:** {row.description}")
        lines.append(f"- **Số bài (nhãn chính):** {row.n_docs} ({row.share * 100:.2f}%)")
        if hasattr(row, "n_docs_soft"):
            lines.append(f"- **Số bài (nhãn mờ):** {row.n_docs_soft} ({row.share_soft * 100:.2f}%)")
        lines.append(f"- **Từ khóa:** {row.top_words}")
        lines.append(f"- **Thực thể nổi bật:** {row.entities or 'Không có'}")
        lines.append("- **Bài báo tiêu biểu:**")
        top_idx = np.argsort(-M[:, t], kind="stable")[:n_samples]
        for idx in top_idx:
            art = df.iloc[int(idx)]
            title = str(art.get("title", "")).strip()
            src = str(art.get("source", "")).strip()
            month = str(art.get("month", "")).strip()
            score = float(M[int(idx), t])
            lines.append(f"  - [{src} | {month} | {score:.2f}] {title}")
        lines.append("")

    (TABLES / "topics_detail.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: dict, use_gemini: bool = True) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    lbl_cfg = cfg.get("labeling") or {}
    soft_cfg = cfg.get("soft_labels") or {}
    final_model = str(lbl_cfg.get("final_model", "nmf"))
    n_top_words = int(lbl_cfg.get("top_words", lbl_cfg.get("n_top_words", 15)))
    n_sample_docs = int(lbl_cfg.get("sample_docs", lbl_cfg.get("n_sample_docs", 8)))
    gemini_model = str(lbl_cfg.get("gemini_model") or lbl_cfg.get("model") or "gemini-2.5-flash")

    tau = float(soft_cfg.get("tau", 0.2))
    max_labels = int(soft_cfg.get("max_labels", 3))
    tau_sweep_vals = soft_cfg.get("tau_sweep", [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])

    df = load_articles()
    doc_topic_path = MODELS / f"doc_topic_{final_model}.npy"
    if not doc_topic_path.exists():
        raise SystemExit(f"Không tìm thấy {doc_topic_path}. Hãy chạy bước compare_models trước.")

    M = np.asarray(np.load(doc_topic_path), dtype=float)
    if M.shape[0] != len(df):
        raise ValueError(f"Số dòng {doc_topic_path} ({M.shape[0]}) không khớp articles_clean.csv ({len(df)}).")

    # Đảm bảo mỗi hàng có tổng bằng 1
    row_sums = M.sum(axis=1, keepdims=True)
    M = np.where(row_sums > 0, M / np.maximum(row_sums, 1e-12), 1.0 / M.shape[1])

    n_docs, n_topics = M.shape
    primary_topics = M.argmax(axis=1).astype(int)
    primary_scores = M[np.arange(n_docs), primary_topics]

    # Đọc top_words của mô hình (nếu có) và tính thêm c-TF-IDF để có trọng số vẽ word cloud
    top_words_json_path = MODELS / f"top_words_{final_model}.json"
    model_top_words: list[list[str]] = []
    if top_words_json_path.exists():
        model_top_words = json.loads(top_words_json_path.read_text(encoding="utf-8"))

    ctfidf = CTfidf(df["text_clean"].tolist())
    ctfidf_top = ctfidf.top_words(primary_topics, top_n=max(40, n_top_words))

    # Gán nhãn mờ
    multi_labels = assign_multi_labels(M, tau=tau, max_labels=max_labels)
    soft_counts = Counter(t for labs in multi_labels for t in labs)

    # Khởi tạo Gemini và cache (nếu chạy lại nhiều lần không tốn quota)
    client = _init_gemini_client(use_gemini=use_gemini)
    cache_path = TABLES / "gemini_topics_cache.json"
    cache: dict[str, dict] = {}
    if client is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}

    topic_rows = []
    topic_names: dict[int, str] = {}
    topic_word_freqs: dict[int, dict[str, float]] = {}

    print(f"Đặt tên và mô tả {n_topics} chủ đề (mô hình: {final_model}, Gemini: {'bật' if client else 'tắt'})...")
    for t in range(n_topics):
        mask = primary_topics == t
        df_t = df.loc[mask]
        n_t = int(mask.sum())

        # Từ khóa kết hợp từ mô hình và c-TF-IDF
        ctf_pairs = ctfidf_top.get(t, [])
        raw_words = [w for w, _ in ctf_pairs[:n_top_words]]
        if len(raw_words) < n_top_words and t < len(model_top_words):
            for w in model_top_words[t]:
                if w not in raw_words:
                    raw_words.append(w)
            raw_words = raw_words[:n_top_words]
        elif not raw_words and t < len(model_top_words):
            raw_words = list(model_top_words[t][:n_top_words])

        # Trọng số cho word cloud
        if ctf_pairs:
            freqs = {_pretty_word(w): float(score) for w, score in ctf_pairs if score > 0}
        else:
            freqs = {_pretty_word(w): float(len(raw_words) - i) for i, w in enumerate(raw_words)}
        topic_word_freqs[t] = freqs

        # Bài báo tiêu biểu (theo điểm thành viên cao nhất)
        rep_idx = np.argsort(-M[:, t], kind="stable")[:n_sample_docs]
        rep_df = df.iloc[rep_idx]
        entities = extract_entities(df_t if len(df_t) > 0 else rep_df, top_n=8)

        # Đặt tên chủ đề
        cache_key = str(t)
        if client is not None:
            if cache_key in cache and cache[cache_key].get("name"):
                info = cache[cache_key]
            else:
                sample_titles = rep_df["title"].astype(str).tolist() if "title" in rep_df.columns else []
                sample_sapos = rep_df["sapo"].astype(str).tolist() if "sapo" in rep_df.columns else [""] * len(sample_titles)
                info = _name_topic_with_gemini(
                    client, gemini_model, t, raw_words, entities, sample_titles, sample_sapos
                )
                cache[cache_key] = info
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(0.4)
        else:
            info = _fallback_label(t, raw_words)

        topic_names[t] = info["name"]
        topic_rows.append({
            "topic": t,
            "name": info["name"],
            "description": info["description"],
            "n_docs": n_t,
            "share": round(n_t / n_docs, 4) if n_docs else 0.0,
            "n_docs_soft": int(soft_counts.get(t, 0)),
            "share_soft": round(soft_counts.get(t, 0) / n_docs, 4) if n_docs else 0.0,
            "top_words": ", ".join(_pretty_word(w) for w in raw_words),
            "entities": ", ".join(entities),
        })
        print(f"  T{t:02d} ({n_t:4d} bài): {info['name']}")

    # 1. Lưu results/tables/topics.csv
    topics_df = pd.DataFrame(topic_rows)
    topics_df.to_csv(TABLES / "topics.csv", index=False, encoding="utf-8-sig")

    # 2. Lưu results/tables/doc_topics.csv (giữ đúng thứ tự articles_clean.csv)
    doc_topics_df = pd.DataFrame({
        "url": df["url"] if "url" in df.columns else "",
        "title": df["title"] if "title" in df.columns else "",
        "source": df["source"] if "source" in df.columns else "",
        "month": df["month"] if "month" in df.columns else "",
        "primary_topic": primary_topics,
        "primary_topic_name": [topic_names[t] for t in primary_topics],
        "primary_score": np.round(primary_scores, 4),
        "topics": [";".join(str(x) for x in labs) for labs in multi_labels],
        "n_labels": [len(labs) for labs in multi_labels],
    })
    doc_topics_df.to_csv(TABLES / "doc_topics.csv", index=False, encoding="utf-8-sig")

    # 3. Lưu word cloud từng chủ đề + lưới tổng hợp
    _plot_wordclouds(topic_word_freqs, topic_names)

    # 4. Lưu tài liệu chi tiết chủ đề cho báo cáo
    _write_topics_detail_md(topics_df, df, M, n_samples=5)

    # 5. Khảo sát ngưỡng tau cho nhãn mờ
    df_tau = sweep_tau(M, taus=[float(x) for x in tau_sweep_vals], max_labels=max_labels)
    df_tau.to_csv(TABLES / "soft_label_tau.csv", index=False, encoding="utf-8-sig")
    _plot_tau_sweep(df_tau, chosen_tau=tau)

    # 6. Ma trận đồng xuất hiện chủ đề
    co_mat = topic_cooccurrence(multi_labels, n_topics=n_topics)
    co_labels = [f"T{t:02d}" for t in range(n_topics)]
    pd.DataFrame(co_mat, index=co_labels, columns=co_labels).to_csv(
        TABLES / "topic_cooccurrence.csv", encoding="utf-8-sig"
    )
    _plot_cooccurrence(co_mat, topic_names)

    print(f"\nĐã lưu xong kết quả gán nhãn tại {TABLES} và {FIGURES}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gemini", action="store_true", help="không gọi Gemini")
    args = parser.parse_args()
    run(load_config(), use_gemini=not args.no_gemini)


if __name__ == "__main__":
    main()
