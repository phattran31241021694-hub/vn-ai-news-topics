"""Ứng dụng demo. Người phụ trách: Trí.   Chạy: streamlit run app/streamlit_app.py   (sau python run_pipeline.py)

App chỉ TẢI model, vector, bảng và hình đã lưu trong results/ và data/, không huấn luyện lại.
Phần dự đoán bài mới dùng NMF trên TF-IDF (mô hình cuối, labeling.final_model = nmf).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import DATA, FIGURES, MODELS, TABLES, load_config  # noqa: E402

st.set_page_config(page_title="Chủ đề tin tức AI tiếng Việt", layout="wide")
cfg = load_config()


@st.cache_resource
def load_all():
    from scipy import sparse
    vec = joblib.load(MODELS / "tfidf_vectorizer.joblib")
    nmf = joblib.load(MODELS / "nmf.joblib")
    X = sparse.load_npz(DATA / "X_tfidf.npz")
    topics = pd.read_csv(TABLES / "topics.csv")
    docs = pd.read_csv(TABLES / "doc_topics.csv")
    return vec, nmf, X, topics, docs


def show_img(path, caption=None):
    st.image(str(path), caption=caption, width="stretch")


st.title("Phân cụm và mô hình hóa chủ đề tin tức AI tiếng Việt")
vec, nmf, X, topics, docs = load_all()

name_of = dict(zip(topics["topic"], topics["name"]))
tab_predict, tab_explore, tab_time, tab_eval = st.tabs(
    ["Dự đoán chủ đề", "Khám phá chủ đề", "Theo thời gian", "So sánh mô hình"])

with tab_predict:
    text = st.text_area("Dán tiêu đề và nội dung bài báo", height=250)
    tau = st.slider("Ngưỡng nhãn mờ τ", 0.05, 0.5, float(cfg["soft_labels"]["tau"]), 0.05)
    if st.button("Phân tích", type="primary") and text.strip():
        from sklearn.preprocessing import normalize
        from src.preprocess import clean_one
        from src.soft_labels import assign_multi_labels
        with st.spinner("Đang tách từ..."):
            clean = clean_one(text)
        x = vec.transform([clean])
        if x.nnz == 0:
            st.warning("Bài quá ngắn hoặc không có từ nào trong từ điển.")
            st.stop()
        w = nmf.transform(x)[0]
        m = w / w.sum() if w.sum() > 0 else w
        chosen = assign_multi_labels(m[None], tau, cfg["soft_labels"]["max_labels"])[0]
        st.subheader("Chủ đề của bài")
        st.write(" + ".join(f"**{name_of[j]}** ({m[j]:.0%})" for j in chosen))
        st.bar_chart(pd.Series(m, index=[f"{j}. {name_of[j]}" for j in range(len(m))]).sort_values(ascending=False)
                     .head(5))
        cols = st.columns(len(chosen))
        for c, j in zip(cols, chosen):
            with c:
                row = topics.loc[topics["topic"] == j].iloc[0]
                st.markdown(f"**{j}. {row['name']}**")
                if isinstance(row["description"], str) and row["description"]:
                    st.caption(row["description"])
                show_img(FIGURES / "wordclouds" / f"topic_{j:02d}.png")
                st.caption("Từ khóa: " + row["top_words"])
        st.subheader("5 bài tương tự nhất (cosine TF-IDF)")
        sims = (X @ normalize(x).T).toarray().ravel()
        top = np.argsort(sims)[::-1][:5]
        st.dataframe(docs.iloc[top][["title", "source", "month", "url"]].assign(cosine=sims[top].round(3)),
                     hide_index=True, width="stretch")

with tab_explore:
    t = st.selectbox("Chủ đề", topics["topic"], format_func=lambda i: f"{i}. {name_of[i]}")
    row = topics.loc[topics["topic"] == t].iloc[0]
    c1, c2 = st.columns([3, 2])
    with c1:
        show_img(FIGURES / "wordclouds" / f"topic_{t:02d}.png")
    with c2:
        st.metric("Số bài (chủ đề chính)", int(row["n_docs"]))
        st.metric("Tỷ trọng (điểm thành viên)", f"{row['share']:.1%}")
        if isinstance(row["description"], str) and row["description"]:
            st.write(row["description"])
        st.write("**Từ khóa:** " + row["top_words"])
        st.write("**Danh từ riêng:** " + str(row["entities"]))
    st.write("**Bài tiêu biểu**")
    st.dataframe(docs[docs["primary_topic"] == t].sort_values("primary_score", ascending=False)
                 .head(10)[["title", "source", "month", "primary_score", "topics", "url"]],
                 hide_index=True, width="stretch")
    share = pd.read_csv(TABLES / "topic_share_by_quarter.csv", index_col=0)
    st.write("**Tỷ trọng chủ đề này theo quý**")
    st.line_chart(share.iloc[:, t])
    st.divider()
    show_img(FIGURES / "topic_share_by_quarter.png", "Tỷ trọng mọi chủ đề theo quý")
    show_img(FIGURES / "topic_share_by_source.png", "Tỷ trọng chủ đề theo nguồn báo")
    show_img(FIGURES / "topic_by_category.png", "Đối chiếu chủ đề với chuyên mục của báo")
    c1, c2 = st.columns(2)
    with c1:
        show_img(FIGURES / "soft_label_tau.png", "Số nhãn mỗi bài theo ngưỡng τ")
    with c2:
        show_img(FIGURES / "topic_cooccurrence.png", "Đồng xuất hiện chủ đề")

with tab_time:
    show_img(FIGURES / "timeline_overall.png")
    st.caption("Mỗi quý: 3 chủ đề có tỷ trọng lớn nhất, 2 bài điểm cao nhất của mỗi chủ đề trong quý, và câu tóm "
               "tắt Gemini viết chỉ từ tiêu đề + sapo của các bài đó.")
    md = (TABLES / "timeline.md").read_text(encoding="utf-8")
    st.markdown(md.split("\n", 1)[1])   # bỏ dòng tiêu đề "# ..." trùng tên tab

with tab_eval:
    comp = pd.read_csv(TABLES / "comparison.csv")
    keep = [c for c in comp.columns if c.endswith("_mean") or c in ("representation", "model")]
    st.dataframe(comp[keep].rename(columns=lambda c: c.replace("_mean", "")), hide_index=True,
                 width="stretch")
    st.caption("C_v, NPMI so được giữa mọi mô hình; silhouette chỉ so giữa các mô hình "
               "cùng biểu diễn. Trung bình qua 3 seed với K-means và LDA.")
    show_img(FIGURES / "sweep_k.png", "Chọn số chủ đề k")
