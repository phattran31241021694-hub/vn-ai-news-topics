"""App demo: chỉ đọc kết quả đã lưu, không huấn luyện lại. Người phụ trách: Trí.
Chạy: streamlit run app/streamlit_app.py"""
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
    c1, c2 = st.columns(2)
    with c1:
        show_img(FIGURES / "soft_label_tau.png", "Số nhãn mỗi bài theo ngưỡng τ")
    with c2:
        show_img(FIGURES / "topic_cooccurrence.png", "Đồng xuất hiện chủ đề")

with tab_time:
    show_img(FIGURES / "timeline_overall.png")
    st.caption("Mỗi quý: 3 chủ đề lớn nhất, 2 bài tiêu biểu mỗi chủ đề và câu tóm tắt.")
    md = (TABLES / "timeline.md").read_text(encoding="utf-8")
    st.markdown(md.split("\n", 1)[1])   # bỏ dòng tiêu đề

with tab_eval:
    comp = pd.read_csv(TABLES / "comparison.csv")
    st.subheader("Chất lượng cụm và chủ đề")
    keep = [c for c in comp.columns if c.endswith("_mean") and c not in ("nmi_mean", "ari_mean")
            or c in ("representation", "model", "c_v_ctfidf", "c_npmi_ctfidf", "nmi_300", "ari_300", "ami_300")]
    st.dataframe(comp[keep].rename(columns=lambda c: c.replace("_mean", "").replace("_300", "")), hide_index=True,
                 width="stretch", height=35 * (len(comp) + 1) + 3)
    st.caption("So mọi mô hình: xem c_v_ctfidf, c_npmi_ctfidf (cùng cách lấy từ khóa) và ami (khớp với 300 bài đã gán nhãn). "
               "silhouette, compactness, separation chỉ so trong cùng biểu diễn.")

    st.subheader("So sánh trên cùng biểu diễn SBERT")
    st.dataframe(comp.loc[comp["representation"] == "sbert",
                          ["model", "n_clusters_mean", "noise_ratio_mean", "largest_cluster_share_mean",
                           "silhouette_cos_mean", "c_v_ctfidf", "c_npmi_ctfidf", "ami_300"]]
                 .rename(columns=lambda c: c.replace("_mean", "").replace("_300", "")), hide_index=True, width="stretch")
    st.caption("HDBSCAN và BERTopic bỏ 28% bài nhiễu khi chấm; Agglomerative dồn gần hết bài vào một cụm.")

    st.subheader("Đối chiếu với 300 bài đã gán nhãn")
    st.write("300 bài ngẫu nhiên, 15 nhãn nội dung, thành viên nhóm đã kiểm tra và chốt.")
    show_img(FIGURES / "topic_by_label.png", "Mỗi hàng: % bài của một chủ đề NMF thuộc từng nhãn")
    with st.expander("Xem 300 bài và nhãn"):
        st.dataframe(pd.read_csv(DATA / "nhan_300_bai.csv")[["stt", "tieu_de", "nhan", "bao", "url"]],
                     hide_index=True, width="stretch")

    st.subheader("Thời gian chạy (tham khảo)")
    runs = pd.read_csv(TABLES / "run_time.csv")
    prep = runs[runs["step"] == "vectorize"].set_index("representation")["seconds"]
    seconds = (runs[runs["step"] == "model"].groupby(["representation", "model"])["seconds"].median()
               .rename("Giây").reset_index())
    seconds["Mô hình"] = seconds["representation"] + " · " + seconds["model"]
    st.bar_chart(seconds, x="Mô hình", y="Giây", horizontal=True, sort="Giây", height=520)
    st.caption(f"Trung vị 3 lần chạy, máy 4 nhân. Chưa gồm tạo vector: TF-IDF {prep['tfidf']:.0f} giây, "
               f"Doc2Vec {prep['doc2vec']:.0f} giây; SBERT chạy trên Colab nên không đo.")

    st.subheader("Chọn số chủ đề k")
    show_img(FIGURES / "sweep_k.png")
