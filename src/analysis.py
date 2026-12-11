"""Phân tích chủ đề theo thời gian và theo nguồn báo, đối chiếu với chuyên mục. PHẦN CỦA QUÂN (xem HUONG_DAN_Quan.md).

    python -m src.analysis        # chạy sau python -m src.labeling

Đầu vào có sẵn: data/articles_clean.csv (cột month, source, category), results/models/doc_topic_nmf.npy,
                results/tables/topics.csv (tên chủ đề), src.categories.reference_labels (chuyên mục đã gộp),
                src.evaluate.external (NMI, ARI).
Đầu ra bắt buộc (app đọc):
  results/tables/topic_share_by_quarter.csv   hàng = quý, cột = chủ đề theo thứ tự 0..K-1, giá trị = tỷ trọng
  results/figures/topic_share_by_quarter.png, topic_share_by_source.png
Đầu ra nên có cho báo cáo: xu hướng tăng giảm, kiểm định chủ đề có phụ thuộc nguồn báo không,
                           bảng/hình chủ đề x chuyên mục của báo.
"""
from src.config import load_config


def run(cfg: dict) -> None:
    raise NotImplementedError("Quân chưa viết src/analysis.py")


if __name__ == "__main__":
    run(load_config())
