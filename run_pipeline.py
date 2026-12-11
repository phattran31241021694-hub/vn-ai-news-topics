"""Chạy cả đồ án bằng một lệnh, từ đầu, theo đúng thứ tự. Không bước nào dùng kết quả của lần chạy trước.

    python run_pipeline.py                 # dùng dữ liệu đã cào (data/articles_raw.csv.gz), chạy mọi bước còn lại
    python run_pipeline.py --cao           # cào lại từ đầu (xóa dữ liệu cũ, mất vài giờ) rồi chạy tiếp
    python run_pipeline.py --truyen-thong  # chỉ phần chung: tiền xử lý, EDA, vector, chọn k, mô hình truyền thống
                                           # (bỏ SBERT, HDBSCAN, BERTopic, đặt tên chủ đề, phân tích, app)
    python run_pipeline.py --khong-sbert   # chạy thử: bỏ SBERT/BERTopic, không dừng chờ Colab
    python run_pipeline.py --khong-gemini  # tên chủ đề tạm = 3 từ khóa đầu, không tóm tắt theo quý
    python run_pipeline.py --khong-app     # không mở app ở cuối

Thứ tự (mỗi bước là một file trong src/, chạy được riêng bằng python -m src.<tên>):
    0. crawl            cào dữ liệu (chỉ khi có --cao)                          A
    1. preprocess       tiền xử lý -> data/articles_clean.csv                     A
    2. eda              thống kê mô tả                                            A
    3. features         TF-IDF, Doc2Vec                                           B
    4. SBERT            dừng, chờ chạy notebook trên Colab và chép X_sbert.npy   Trí
    5. select_k         quét k, tự chọn k, tham số HDBSCAN                        B
    6. compare_models   so sánh và đánh giá mọi mô hình (kể cả HDBSCAN, BERTopic) B, Trí
    7. labeling         đặt tên chủ đề (Gemini), word cloud, nhãn mờ              Quân
    8. analysis         chủ đề theo thời gian, theo báo, đối chiếu chuyên mục     Quân
    9. timeline         nội dung theo quý                                         Quân
   10. app              streamlit run app/streamlit_app.py                        Trí
"""
import argparse
import gzip
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
RAW_GZ, RAW_CSV = DATA / "articles_raw.csv.gz", DATA / "articles_raw.csv"
CLEAN_CSV, SBERT = DATA / "articles_clean.csv", DATA / "X_sbert.npy"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # in được tiếng Việt cả khi ghi log ra file trên Windows


def step(title: str, module: str, *args: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    t = time.time()
    if subprocess.run([sys.executable, "-m", f"src.{module}", *args], cwd=ROOT, env=ENV).returncode != 0:
        raise SystemExit(f"\nDỪNG ở bước '{title}': src/{module}.py lỗi hoặc chưa viết xong (xem thông báo phía trên).")
    print(f"--- xong sau {(time.time() - t) / 60:.1f} phút", flush=True)


def remove_old_outputs() -> None:
    """Xóa mọi thứ các bước sau tạo ra: dữ liệu đã xử lý, vector, mô hình, bảng, hình, cache tên chủ đề Gemini."""
    for f in DATA.iterdir():
        if f.name.startswith("X_") or f.name == CLEAN_CSV.name:
            f.unlink()
    for sub in ["tables", "figures", "models"]:
        d = RESULTS / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        (d / ".gitkeep").touch()
    print("Đã xóa kết quả cũ trong data/ và results/ (giữ dữ liệu gốc articles_raw).")


def crawl() -> None:
    for f in [RAW_GZ, RAW_CSV, DATA / "articles_skipped.txt"]:
        f.unlink(missing_ok=True)
    step("0. Cào dữ liệu từ đầu", "crawl")
    with open(RAW_CSV, "rb") as f, gzip.open(RAW_GZ, "wb", compresslevel=9) as g:
        shutil.copyfileobj(f, g)   # bản nén để up lên GitHub (giới hạn 25 MB)
    RAW_CSV.unlink()


def wait_for_sbert() -> None:
    import numpy as np
    import pandas as pd
    n = len(pd.read_csv(CLEAN_CSV, usecols=["url"]))
    print(f"""
{'=' * 70}
4. SBERT: DỪNG, chạy trên Google Colab (xem HUONG_DAN_Tri.md)
{'=' * 70}
  1. Tải data/articles_clean.csv ({n} bài) lên Colab và chạy notebook SBERT.
  2. Tải file X_sbert.npy về, chép vào {DATA}
  3. Quay lại đây bấm Enter.""")
    while True:
        input("\nĐã chép X_sbert.npy? Bấm Enter để kiểm tra... ")
        if not SBERT.exists():
            print(f"Chưa thấy {SBERT}.")
        elif SBERT.stat().st_mtime < CLEAN_CSV.stat().st_mtime:
            print("X_sbert.npy cũ hơn articles_clean.csv của lần chạy này: hãy tính lại trên Colab.")
        elif (rows := np.load(SBERT, mmap_mode="r").shape[0]) != n:
            print(f"X_sbert.npy có {rows} dòng, articles_clean.csv có {n} bài: không khớp, hãy tính lại.")
        else:
            print(f"X_sbert.npy hợp lệ ({n} dòng). Chạy tiếp.")
            return


def main() -> None:
    p = argparse.ArgumentParser(description="Chạy cả đồ án từ đầu")
    p.add_argument("--cao", action="store_true", help="cào lại dữ liệu từ đầu (mất vài giờ)")
    p.add_argument("--truyen-thong", action="store_true",
                   help="chỉ phần chung tới so sánh mô hình truyền thống; dừng trước phần của Trí và Quân")
    p.add_argument("--khong-sbert", action="store_true", help="bỏ SBERT/BERTopic, không dừng chờ Colab")
    p.add_argument("--khong-gemini", action="store_true", help="không gọi Gemini")
    p.add_argument("--khong-app", action="store_true", help="không mở app ở cuối")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()

    remove_old_outputs()
    if a.cao:
        crawl()
    if not (RAW_GZ.exists() or RAW_CSV.exists()):
        raise SystemExit("Không có data/articles_raw.csv.gz. Chạy với --cao để cào dữ liệu.")
    gemini = ["--no-gemini"] if a.khong_gemini else []

    step("1. Tiền xử lý", "preprocess")
    step("2. Thống kê mô tả (EDA)", "eda")
    step("3. Vector hóa: TF-IDF, Doc2Vec", "features")
    if a.truyen_thong:
        step("5. Chọn số cụm k", "select_k", "--truyen-thong")
        step("6. So sánh và đánh giá mô hình truyền thống", "compare_models", "--truyen-thong")
        print(f"\nXONG phần chung sau {(time.time() - t0) / 60:.0f} phút. Kết quả trong {RESULTS}.\n"
              "Chưa chạy: SBERT, HDBSCAN, BERTopic, app (Trí); đặt tên chủ đề, nhãn mờ, phân tích, dòng thời gian (Quân).")
        return
    if not a.khong_sbert:
        wait_for_sbert()
    step("5. Chọn số cụm k và tham số HDBSCAN", "select_k")
    step("6. So sánh và đánh giá mô hình", "compare_models")
    step("7. Đặt tên chủ đề, word cloud, nhãn mờ", "labeling", *gemini)
    step("8. Phân tích theo thời gian và theo báo", "analysis")
    step("9. Nội dung theo quý", "timeline", *gemini)
    print(f"\nXONG toàn bộ sau {(time.time() - t0) / 60:.0f} phút. Kết quả trong {RESULTS}")

    if not a.khong_app:
        print("\n10. Mở app (Ctrl+C để tắt)")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py"], cwd=ROOT)


if __name__ == "__main__":
    main()
