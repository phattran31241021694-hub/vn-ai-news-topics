"""Đặt tên và mô tả chủ đề, word cloud, nhãn mờ. Người phụ trách: Quân.

    python -m src.labeling              # gọi Gemini đặt tên (key trong .env)
    python -m src.labeling --no-gemini  # tên tạm = 3 từ khóa đầu

Đọc results/models/doc_topic_<labeling.final_model>.npy (bước compare_models tạo ra). Mỗi chủ đề có:
  - từ khóa c-TF-IDF (gộp các bài có chủ đề chính là nó thành một văn bản), dùng cho tên và word cloud;
  - danh từ riêng hay gặp (underthesea.pos_tag trên tiêu đề các bài điểm cao nhất);
  - các bài tiêu biểu (điểm thành viên cao nhất), kèm sapo gốc;
  - tên và mô tả do Gemini viết từ ba thứ trên (temperature 0); chủ đề có trong labeling.names (config.yaml)
    thì dùng tên sửa tay ở đó.

Đầu ra (app và các bước sau đọc):
  results/tables/topics.csv          topic, name, description, n_docs, share, top_words, entities, bài tiêu biểu
  results/tables/doc_topics.csv      mỗi bài (cùng thứ tự articles_clean.csv.gz): url, title, source, month,
                                     primary_topic, primary_score, topics (nhãn mờ, nối bằng ";"), scores, n_labels
  results/tables/topics_detail.md, soft_label_tau.csv, topic_cooccurrence.csv
  results/figures/wordclouds/topic_XX.png, wordclouds.png, soft_label_tau.png, topic_cooccurrence.png
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FIGURES, MODELS, ROOT, TABLES, load_config
from src.evaluate import CTfidf


def load_membership(name: str, n_docs: int) -> np.ndarray:
    """Ma trận điểm thành viên N x K của mô hình cuối, mỗi hàng tổng = 1."""
    M = np.load(MODELS / f"doc_topic_{name}.npy")
    return M / np.maximum(M.sum(axis=1, keepdims=True), 1e-12)


def topic_names() -> dict[int, str]:
    """{chủ đề: tên} từ topics.csv (bước này tạo ra; analysis và timeline đọc)."""
    t = pd.read_csv(TABLES / "topics.csv", encoding="utf-8-sig")
    return dict(zip(t["topic"].astype(int), t["name"]))


def top_entities(titles: list[str], top_n: int = 8) -> list[str]:
    """Danh từ riêng (nhãn Np của underthesea.pos_tag) xuất hiện ở nhiều tiêu đề nhất.
    Dùng pos_tag thay vì ner vì ner của underthesea hay gán nhầm loại (Nvidia -> PER) với tin công nghệ."""
    from underthesea import pos_tag
    counts = Counter()
    for t in titles:
        counts.update({w for w, tag in pos_tag(t) if tag == "Np" and len(w) > 1})
    return [w for w, _ in counts.most_common(top_n)]


# ---------------------------------------------------------------- Gemini (timeline cũng dùng)

PROMPT = """Bạn là biên tập viên mảng công nghệ. Dưới đây là một chủ đề tìm được tự động từ tin tức tiếng Việt về
trí tuệ nhân tạo (2023-2026).
Từ khóa (đã tách từ, dấu _ nối các tiếng): {words}
Danh từ riêng hay gặp: {entities}
Tiêu đề bài tiêu biểu:
{titles}

Hãy đặt cho chủ đề này một tên tiếng Việt ngắn (2 đến 6 từ) và một câu mô tả (dưới 30 từ). Chỉ dựa vào thông tin trên.
Trả về JSON đúng dạng: {{"name": "...", "description": "..."}}"""


def call_gemini(prompt: str, cfg: dict, json_mode: bool = True) -> str:
    """Gọi Gemini (temperature 0, key trong .env), trả về văn bản. Nghỉ gemini_sleep_seconds sau mỗi lượt."""
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types
    load_dotenv(ROOT / ".env")
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))   # giữ trong biến: client tạm bị dọn ngay -> "client has been closed"
    conf = types.GenerateContentConfig(temperature=0,
                                       response_mime_type="application/json" if json_mode else "text/plain")
    text = client.models.generate_content(model=cfg["labeling"]["gemini_model"], contents=prompt, config=conf).text
    time.sleep(cfg["labeling"]["gemini_sleep_seconds"])
    return text


def name_with_gemini(words, entities, titles, cfg: dict) -> dict:
    """{"name": ..., "description": ...} do Gemini viết."""
    prompt = PROMPT.format(words=", ".join(words), entities=", ".join(entities) or "(không có)",
                           titles="\n".join(f"- {t}" for t in titles))
    return json.loads(call_gemini(prompt, cfg))


# ---------------------------------------------------------------- đầu ra

def write_topics_markdown(topics: pd.DataFrame, path: Path) -> None:
    """Mỗi chủ đề một mục để dán vào báo cáo. Bài tiêu biểu ghi tiêu đề + sapo GỐC (không qua Gemini)
    để người đọc tự kiểm tra tên và mô tả có khớp không."""
    parts = []
    for _, r in topics.iterrows():
        lines = [f"## {r['topic']}. {r['name']}", "",
                 f"*{int(r['n_docs'])} bài (chủ đề chính), tỷ trọng {float(r['share']):.1%}*", ""]
        if isinstance(r["description"], str) and r["description"].strip():
            lines += [r["description"].strip(), ""]
        lines += [f"**Từ khóa:** {str(r['top_words']).replace('_', ' ')}", "", "**Bài tiêu biểu:**", ""]
        for t, s in zip(str(r["representative_titles"]).split(" || "), str(r["representative_sapos"]).split(" || ")):
            lines += [f"- **{t}**", f"  {s}"]
        parts.append("\n".join(lines) + "\n")
    path.write_text("# Mô tả các chủ đề\n\n" + "\n".join(parts), encoding="utf-8")


def make_wordcloud(word_weights: dict):
    import matplotlib
    from wordcloud import WordCloud
    font = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")   # đủ dấu tiếng Việt
    wc = WordCloud(width=800, height=450, background_color="white", font_path=font, colormap="viridis",
                   random_state=42, prefer_horizontal=0.95)
    return wc.generate_from_frequencies({w.replace("_", " "): v for w, v in word_weights.items()})


def run(cfg: dict, use_gemini: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from src.features import load_articles
    from src.soft_labels import assign_multi_labels, cooccurrence, label_count_by_tau

    lc, sc = cfg["labeling"], cfg["soft_labels"]
    name = lc["final_model"]
    df = load_articles()
    M = load_membership(name, len(df))
    K = M.shape[1]
    primary = M.argmax(1)
    print(f"Mô hình {name}: {len(df)} bài, {K} chủ đề")

    words50 = CTfidf(df["text_clean"].tolist()).top_words(primary, 50)

    rows, clouds = [], {}
    (FIGURES / "wordclouds").mkdir(parents=True, exist_ok=True)
    for t in range(K):
        words = [w for w, _ in words50.get(t, [])][:lc["top_n_words"]]
        top_idx = np.argsort(M[:, t])[::-1][:lc["n_docs_for_entities"]]
        entities = top_entities(df["title"].iloc[top_idx].tolist())
        rep = top_idx[:lc["n_representative_docs"]]
        titles = df["title"].iloc[rep].tolist()
        if t in (lc.get("names") or {}):
            info = lc["names"][t]
        elif use_gemini:
            info = name_with_gemini(words, entities, titles, cfg)
        else:
            info = {"name": " / ".join(w.replace("_", " ") for w in words[:3]), "description": ""}
        print(f"  {t:2d}. {info['name']}  |  {' '.join(words[:6])}")
        rows.append({"topic": t, "name": info["name"], "description": info["description"],
                     "n_docs": int((primary == t).sum()), "share": float(M[:, t].mean()),
                     "top_words": ", ".join(words), "entities": ", ".join(entities),
                     "representative_titles": " || ".join(titles),
                     "representative_sapos": " || ".join(df["sapo"].iloc[rep])})
        if t in words50:   # chủ đề không là chủ đề chính của bài nào thì không có từ khóa c-TF-IDF
            clouds[t] = make_wordcloud(dict(words50[t]))
            clouds[t].to_file(str(FIGURES / "wordclouds" / f"topic_{t:02d}.png"))
    topics = pd.DataFrame(rows)
    topics.to_csv(TABLES / "topics.csv", index=False, encoding="utf-8-sig")
    write_topics_markdown(topics, TABLES / "topics_detail.md")

    # Lưới word cloud cho báo cáo
    ncol = 3
    fig, axes = plt.subplots(int(np.ceil(K / ncol)), ncol, figsize=(5 * ncol, 3 * np.ceil(K / ncol)))
    for t, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if t in clouds:
            ax.imshow(clouds[t], interpolation="bilinear")
            ax.set_title(f"{t}. {topics.loc[t, 'name']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "wordclouds.png", dpi=110)
    plt.close(fig)

    # Nhãn mờ
    multi = assign_multi_labels(M, sc["tau"], sc["max_labels"])
    pd.DataFrame({
        "url": df["url"], "title": df["title"], "source": df["source"], "month": df["month"],
        "primary_topic": primary, "primary_score": M.max(1).round(4),
        "topics": [";".join(map(str, x)) for x in multi],
        "scores": [";".join(f"{M[i, j]:.3f}" for j in x) for i, x in enumerate(multi)],
        "n_labels": [len(x) for x in multi],
    }).to_csv(TABLES / "doc_topics.csv", index=False, encoding="utf-8-sig")

    tau_df = label_count_by_tau(M, sc["max_labels"])
    tau_df.to_csv(TABLES / "soft_label_tau.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in range(1, sc["max_labels"] + 1):
        ax.plot(tau_df["tau"], tau_df[f"{n}_labels"], marker="o", label=f"{n} nhãn")
    ax.axvline(sc["tau"], color="grey", ls="--", lw=1)
    ax.set(xlabel="Ngưỡng τ", ylabel="Tỷ lệ bài", title="Số nhãn mỗi bài theo ngưỡng τ")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "soft_label_tau.png", dpi=150)
    plt.close(fig)

    C = cooccurrence(multi, K)
    labels = [f"{t}. {n}"[:40] for t, n in zip(topics["topic"], topics["name"])]
    pd.DataFrame(C, index=labels, columns=labels).to_csv(TABLES / "topic_cooccurrence.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(C, annot=True, fmt="d", cmap="Blues", xticklabels=[str(t) for t in range(K)],
                yticklabels=labels, cbar_kws={"label": "Số bài mang cả hai chủ đề"}, ax=ax)
    ax.set_title(f"Đồng xuất hiện chủ đề (nhãn mờ, τ = {sc['tau']})")
    fig.tight_layout()
    fig.savefig(FIGURES / "topic_cooccurrence.png", dpi=150)
    plt.close(fig)

    share = pd.Series([len(x) for x in multi]).value_counts(normalize=True).sort_index()
    print(f"\nNhãn mờ (τ = {sc['tau']}): " + ", ".join(f"{k} nhãn {v:.1%}" for k, v in share.items()))
    print(f"Đã lưu topics.csv, doc_topics.csv trong {TABLES}, word cloud trong {FIGURES}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gemini", action="store_true", help="không gọi Gemini, tên = 3 từ khóa đầu")
    run(load_config(), use_gemini=not parser.parse_args().no_gemini)


if __name__ == "__main__":
    main()
