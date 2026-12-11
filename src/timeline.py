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

from src.config import load_config


def run(cfg: dict, use_gemini: bool = True) -> None:
    raise NotImplementedError("Quân chưa viết src/timeline.py")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gemini", action="store_true", help="không gọi Gemini tóm tắt từng quý")
    args = parser.parse_args()
    run(load_config(), use_gemini=not args.no_gemini)


if __name__ == "__main__":
    main()
