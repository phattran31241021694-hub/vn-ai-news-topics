"""App demo: chủ đề tin tức tiếng Việt về AI. PHẦN CỦA TRÍ.

    streamlit run app/streamlit_app.py

App CHỈ ĐỌC file đã lưu, không huấn luyện lại. File nào chưa có thì mục đó hiện hướng dẫn tạo.
  results/tables/comparison.csv, hdbscan_params.csv, sweep_k.csv          (select_k, compare_models)
  results/tables/topics.csv, doc_topics.csv                               (labeling - Quân)
  results/tables/topic_share_by_quarter.csv, timeline.md                  (analysis, timeline - Quân)
  results/figures/*.png, results/figures/wordclouds/topic_XX.png
  results/models/tfidf_vectorizer.joblib, nmf.joblib, top_words_nmf.json  (dự đoán bài mới)
  data/X_tfidf.npz, data/articles_clean.csv[.gz]                          (tìm bài tương tự)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.preprocessing import normalize

from src.config import CLEAN_CSV, FIGURES, MODELS, TABLES, load_config
from src.features import FILES, load_articles

st.set_page_config(page_title="Chủ đề tin tức AI tiếng Việt", layout="wide")


@st.cache_data
def read_csv(path: str, mtime: float) -> pd.DataFrame:   # mtime: file đổi thì đọc lại
    return pd.read_csv(path, encoding="utf-8-sig")


def table(name: str, step: str) -> pd.DataFrame | None:
    path = TABLES / name
    if not path.exists():
        st.info(f"Chưa có results/tables/{name}. Chạy: {step}")
        return None
    return read_csv(str(path), path.stat().st_mtime)


def figure(name: str, caption: str) -> None:
    if (FIGURES / name).exists():
        st.image(str(FIGURES / name), caption=caption, width="stretch")


@st.cache_resource
def load_model(vec_mtime: float, nmf_mtime: float):
    return joblib.load(MODELS / "tfidf_vectorizer.joblib"), joblib.load(MODELS / "nmf.joblib")


@st.cache_resource
def load_corpus(mtime: float):
    df = load_articles()[["title", "source", "month", "url"]]
    return sparse.load_npz(FILES["tfidf"]), df


def show_similar(X, n: int = 5) -> None:
    """Bài trong kho giống bài mới nhất theo cosine TF-IDF (hai phía đều đã chuẩn hóa L2)."""
    clean = CLEAN_CSV if CLEAN_CSV.exists() else CLEAN_CSV.with_name(CLEAN_CSV.name + ".gz")
    if not (FILES["tfidf"].exists() and clean.exists()):
        st.info("Muốn tìm bài tương tự cần data/X_tfidf.npz và data/articles_clean.csv.")
        return
    corpus, df = load_corpus(FILES["tfidf"].stat().st_mtime)
    if corpus.shape != (len(df), X.shape[1]):
        st.warning("X_tfidf.npz không khớp với dữ liệu hoặc mô hình hiện tại: chạy lại python -m src.features.")
        return
    sims = (corpus @ X.T).toarray().ravel()
    order = [i for i in np.argsort(sims)[::-1][:n] if sims[i] > 0]
    st.subheader("Bài tương tự")
    st.dataframe(df.iloc[order].assign(similarity=sims[order].round(3)), hide_index=True, width="stretch",
                 column_config={"url": st.column_config.LinkColumn("url")})


def topic_names(k: int) -> list[str]:
    """Tên chủ đề từ topics.csv (Quân); chưa có thì ghép 3 từ khóa đầu của NMF."""
    names = [f"Chủ đề {i}" for i in range(k)]
    words = MODELS / "top_words_nmf.json"
    if words.exists():
        for i, w in enumerate(json.loads(words.read_text(encoding="utf-8"))[:k]):
            names[i] = ", ".join(w[:3]).replace("_", " ")
    if (TABLES / "topics.csv").exists():
        t = pd.read_csv(TABLES / "topics.csv", encoding="utf-8-sig")
        for i, n in zip(t["topic"], t["name"]):
            if 0 <= int(i) < k and pd.notna(n):
                names[int(i)] = str(n)
    return names


def pick_labels(M: np.ndarray, cfg: dict) -> tuple[list[int], bool]:
    """Nhãn mờ của một bài. Dùng hàm của Quân; chưa viết thì tạm lấy các chủ đề vượt ngưỡng."""
    s = cfg.get("soft_labels", {})
    tau, max_labels = s.get("tau", 0.2), s.get("max_labels", 3)
    if not isinstance(tau, (int, float)):
        tau = 0.2
    try:
        from src.soft_labels import assign_multi_labels
        return list(assign_multi_labels(M, tau, max_labels)[0]), True
    except NotImplementedError:
        order = np.argsort(M[0])[::-1][:max_labels]
        return [int(j) for n, j in enumerate(order) if n == 0 or M[0, j] >= tau], False


def tab_topics() -> None:
    topics = table("topics.csv", "python -m src.labeling")
    if topics is None:
        return
    topics = topics.sort_values("topic")
    i = st.selectbox("Chủ đề", topics["topic"].astype(int).tolist(),
                     format_func=lambda t: f"{t}. {topics.loc[topics['topic'] == t, 'name'].iloc[0]}")
    row = topics[topics["topic"] == i].iloc[0]
    left, right = st.columns([3, 2])
    with left:
        st.subheader(row["name"])
        st.write(row.get("description", ""))
        a, b = st.columns(2)
        a.metric("Số bài", f"{int(row['n_docs']):,}")
        share = float(row["share"])
        b.metric("Tỷ trọng", f"{share if share > 1 else share * 100:.1f}%")
        st.markdown(f"**Từ khóa:** {str(row.get('top_words', '')).replace('_', ' ')}")
        st.markdown(f"**Thực thể:** {str(row.get('entities', '')).replace('_', ' ')}")
    with right:
        figure(f"wordclouds/topic_{i:02d}.png", "Word cloud")
    docs = table("doc_topics.csv", "python -m src.labeling")
    if docs is not None:
        st.markdown("**Bài tiêu biểu**")
        top = docs[docs["primary_topic"] == i].sort_values("primary_score", ascending=False).head(15)
        st.dataframe(top[["title", "source", "month", "primary_score", "url"]], hide_index=True, width="stretch",
                     column_config={"url": st.column_config.LinkColumn("url")})


def tab_time() -> None:
    share = table("topic_share_by_quarter.csv", "python -m src.analysis")
    if share is not None:
        data = share.set_index(share.columns[0])
        names = topic_names(data.shape[1])
        chosen = st.multiselect("Chủ đề cần xem", names, default=names[:5])
        data.columns = names
        if chosen:
            st.line_chart(data[chosen], x_label="Quý", y_label="Tỷ trọng")
        figure("topic_share_by_quarter.png", "Tỷ trọng chủ đề theo quý")
    figure("topic_share_by_source.png", "Tỷ trọng chủ đề theo báo")
    timeline = TABLES / "timeline.md"
    if timeline.exists():
        lines = timeline.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].startswith("# "):
            lines = lines[1:]
        st.subheader("Nội dung theo quý")
        figure("timeline_overall.png", "Số bài theo thời gian")
        st.markdown("\n".join(lines))
    else:
        st.info("Chưa có results/tables/timeline.md. Chạy: python -m src.timeline")


def tab_predict() -> None:
    files = [MODELS / "tfidf_vectorizer.joblib", MODELS / "nmf.joblib"]
    if not all(f.exists() for f in files):
        st.info("Chưa có mô hình. Chạy: python -m src.features rồi python -m src.compare_models")
        return
    text = st.text_area("Dán tiêu đề và nội dung bài báo", height=250)
    if not st.button("Phân tích", type="primary"):
        return
    if not text.strip():
        st.warning("Chưa có nội dung.")
        return
    from src.preprocess import clean_one
    cfg = load_config()
    vec, nmf = load_model(*(f.stat().st_mtime for f in files))
    X = vec.transform([clean_one(text)])
    W = nmf.transform(X)
    if X.nnz == 0 or W.sum() <= 0:
        st.warning("Bài không có từ nào mô hình đã học, không gán được chủ đề.")
        return
    M = normalize(W + 1e-12, norm="l1")
    names = topic_names(M.shape[1])
    labels, final = pick_labels(M, cfg)
    st.subheader("Chủ đề của bài")
    for j in labels:
        st.markdown(f"- **{names[j]}** (điểm thành viên {M[0, j]:.2f})")
    if not final:
        st.caption("Nhãn mờ đang dùng ngưỡng tạm vì src/soft_labels.py chưa viết xong.")
    order = np.argsort(M[0])[::-1][:8]
    st.bar_chart(pd.DataFrame({"Chủ đề": [names[j] for j in order], "Điểm": M[0, order]}),
                 x="Chủ đề", y="Điểm", horizontal=True)
    show_similar(X)


def tab_models() -> None:
    comp = table("comparison.csv", "python -m src.compare_models")
    if comp is not None:
        st.dataframe(comp, hide_index=True, width="stretch")
        metrics = {c[:-5]: c for c in comp.columns if c.endswith("_mean")}
        if metrics:
            m = st.selectbox("Thước đo", list(metrics), index=list(metrics).index("c_v") if "c_v" in metrics else 0)
            chart = pd.DataFrame({"Mô hình": comp["representation"] + " / " + comp["model"], m: comp[metrics[m]]})
            st.bar_chart(chart, x="Mô hình", y=m, horizontal=True)
        st.caption("Silhouette, compactness, separation chỉ so được giữa các mô hình cùng biểu diễn; "
                   "C_v, NPMI, NMI, ARI so được giữa mọi mô hình.")
    st.subheader("Chọn số cụm k")
    figure("sweep_k.png", "Coherence và silhouette theo k")
    st.subheader("Tham số HDBSCAN")
    params = table("hdbscan_params.csv", "python -m src.select_k")
    if params is not None:
        st.dataframe(params, hide_index=True, width="stretch")


st.title("Phân cụm và mô hình hóa chủ đề tin tức AI tiếng Việt")
st.caption("Dữ liệu GenK, VTV, VnExpress (2023–2026)")
for tab, render in zip(st.tabs(["Chủ đề", "Theo thời gian và báo", "Phân tích bài mới", "So sánh mô hình"]),
                       [tab_topics, tab_time, tab_predict, tab_models]):
    with tab:
        render()
