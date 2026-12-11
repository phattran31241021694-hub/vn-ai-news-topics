"""Ứng dụng demo. PHẦN CỦA TRÍ (xem HUONG_DAN_Tri.md).   Chạy: streamlit run app/streamlit_app.py

App chỉ ĐỌC model, vector, bảng và hình đã lưu, không huấn luyện lại. File có sẵn sau khi chạy pipeline:
  results/models/tfidf_vectorizer.joblib, nmf.joblib   biến bài mới thành điểm chủ đề:
        clean = src.preprocess.clean_one(text); w = nmf.transform(vectorizer.transform([clean]))[0]
  data/X_tfidf.npz, data/articles_clean.csv            tìm bài tương tự
  results/tables/comparison.csv, results/figures/sweep_k.png          so sánh mô hình
  src.soft_labels.assign_multi_labels                  nhãn mờ cho bài mới (Quân viết)
  results/tables/topics.csv, doc_topics.csv, topic_share_by_quarter.csv, timeline.md và hình trong
  results/figures/  (Quân tạo, cột tối thiểu ghi trong src/labeling.py, src/analysis.py, src/timeline.py)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Chủ đề tin tức AI tiếng Việt", layout="wide")
st.title("Phân cụm và mô hình hóa chủ đề tin tức AI tiếng Việt")
st.info("App chưa được viết (phần của Trí). Xem HUONG_DAN_Tri.md.")
