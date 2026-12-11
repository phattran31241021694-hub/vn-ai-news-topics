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

from src.config import load_config


def run(cfg: dict, use_gemini: bool = True) -> None:
    raise NotImplementedError("Quân chưa viết src/labeling.py")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gemini", action="store_true", help="không gọi Gemini")
    args = parser.parse_args()
    run(load_config(), use_gemini=not args.no_gemini)


if __name__ == "__main__":
    main()
