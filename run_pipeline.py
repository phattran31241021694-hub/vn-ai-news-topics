"""Chạy cả đồ án bằng một lệnh, theo đúng thứ tự.

    python run_pipeline.py                 # chạy mọi bước rồi mở app
    python run_pipeline.py --khong-gemini  # tên chủ đề tạm = 3 từ khóa đầu, không tóm tắt theo quý

Trước khi chạy cần có data/X_sbert.npy (tính một lần trên Colab, xem README).
Lưu ý: chạy lại sẽ GHI ĐÈ kết quả có sẵn trong results/. Chỉ muốn xem kết quả thì chạy thẳng app.
Cào dữ liệu chạy riêng: python -m src.crawl

Thứ tự (mỗi bước là một file trong src/, chạy được riêng bằng python -m src.<tên>):
    1. preprocess       tiền xử lý -> data/articles_clean.csv.gz                  My
    2. eda              thống kê mô tả                                            My
    3. features         TF-IDF, Doc2Vec                                           My
    4. select_k         quét k, tự chọn k, tham số HDBSCAN (SBERT)                Phát
    5. compare_models   so sánh và đánh giá mọi mô hình (kể cả HDBSCAN, BERTopic) Phát, Trí
    6. labeling         đặt tên chủ đề (Gemini), word cloud, nhãn mờ              Quân
    7. analysis         chủ đề theo thời gian, theo báo, đối chiếu chuyên mục     Quân
    8. timeline         nội dung theo quý                                         Quân
    9. app              streamlit run app/streamlit_app.py                        Trí
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # in được tiếng Việt cả khi ghi log ra file trên Windows


def step(title: str, module: str, *args: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    t = time.time()
    if subprocess.run([sys.executable, "-m", f"src.{module}", *args], cwd=ROOT, env=ENV).returncode != 0:
        raise SystemExit(f"\nDỪNG ở bước '{title}': src/{module}.py lỗi hoặc chưa viết xong (xem thông báo phía trên).")
    print(f"--- xong sau {(time.time() - t) / 60:.1f} phút", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Chạy cả đồ án")
    p.add_argument("--khong-gemini", action="store_true", help="không gọi Gemini")
    gemini = ["--no-gemini"] if p.parse_args().khong_gemini else []
    if not gemini:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        if not os.getenv("GEMINI_API_KEY"):
            print("Không thấy GEMINI_API_KEY trong .env: chạy như --khong-gemini (tên chủ đề = 3 từ khóa đầu).")
            gemini = ["--no-gemini"]
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    step("1. Tiền xử lý", "preprocess")
    step("2. Thống kê mô tả (EDA)", "eda")
    step("3. Vector hóa: TF-IDF, Doc2Vec", "features")
    step("4. Chọn số cụm k và tham số HDBSCAN", "select_k")
    step("5. So sánh và đánh giá mô hình", "compare_models")
    step("6. Đặt tên chủ đề, word cloud, nhãn mờ", "labeling", *gemini)
    step("7. Phân tích theo thời gian và theo báo", "analysis")
    step("8. Nội dung theo quý", "timeline", *gemini)
    print(f"\nXONG toàn bộ sau {(time.time() - t0) / 60:.0f} phút. Kết quả trong {ROOT / 'results'}")
    print("\n9. Mở app (Ctrl+C để tắt)")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"], cwd=ROOT)


if __name__ == "__main__":
    main()
