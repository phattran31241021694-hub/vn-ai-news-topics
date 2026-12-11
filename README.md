# Phân cụm và mô hình hóa chủ đề tin tức tiếng Việt về AI

Đồ án cuối kỳ môn Xử lý ngôn ngữ tự nhiên. Dữ liệu là 15.508 bài báo về AI từ VnExpress, VTV, GenK (2023–2026),
cào bằng `src/crawl.py`, lưu ở `data/articles_raw.csv.gz` (bản nén).
Đồ án so sánh 3 cách biểu diễn văn bản (TF-IDF, Doc2Vec, SBERT) với các mô hình phân cụm
và mô hình chủ đề, đặt tên chủ đề cho từng cụm, gán nhãn mờ, phân tích theo thời gian và theo báo, rồi làm một app demo.

## Thư mục

```
run_pipeline.py  chạy cả đồ án bằng một lệnh
data/            dữ liệu: articles_raw.csv.gz (dữ liệu gốc, nén), articles_clean.csv (đã xử lý), X_*.np* (vector)
src/             code, mỗi file một bước
results/         bảng kết quả (tables/), hình (figures/), model đã lưu (models/)
app/             app Streamlit
configs/         config.yaml: mọi tham số; category_mapping.csv: gộp chuyên mục của các báo
HUONG_DAN_*.md   việc cần làm của từng bạn
```

## Ai làm file nào

| Người | Phần | File phụ trách | Hướng dẫn |
| --- | --- | --- | --- |
| A | Dữ liệu, tiền xử lý | `src/crawl.py`, `src/preprocess.py`, `src/eda.py` | |
| B | Biểu diễn, phân cụm, đánh giá | `src/features.py` (TF-IDF, Doc2Vec), `src/clustering.py`, `src/evaluate.py`, `src/categories.py`, `src/experiments.py`, `src/select_k.py`, `src/compare_models.py`, `src/topic_models.py` (LDA, LSI, HDP, NMF) | |
| Trí | Học sâu và ứng dụng | `build_sbert` (`src/features.py`), `run_hdbscan` (`src/clustering.py`), `run_bertopic` (`src/topic_models.py`), `app/streamlit_app.py` | `HUONG_DAN_Tri.md` |
| Quân | Chủ đề và phân tích | `src/labeling.py`, `src/soft_labels.py`, `src/analysis.py`, `src/timeline.py` | `HUONG_DAN_Quan.md` |

Mỗi người chỉ sửa file của mình. Như vậy không ai ghi đè lên bài của người khác.
Phần của Trí và Quân đang là khung (hàm báo `NotImplementedError`, docstring ghi rõ đầu vào, đầu ra): viết xong phần ruột
là `python run_pipeline.py` chạy trọn đồ án.

## Cách up file lên GitHub (trên web, không cần cài gì)

Tạo repo lần đầu (một người làm): trên github.com bấm **New repository**, đặt tên, chọn *Private*, bấm
**Create**. Trong repo trống bấm **uploading an existing file**, kéo **toàn bộ nội dung** thư mục đã giải nén
vào, bấm **Commit changes**. Sau đó vào **Settings → Collaborators** mời các thành viên.

Từ đó, mỗi lần up file:

1. Mở repo trên github.com, bấm vào thư mục cần up (ví dụ `src`).
2. Bấm **Add file → Upload files**, kéo file vào.
3. Kéo xuống dưới, ghi một dòng mô tả (ví dụ "Thêm code tiền xử lý"), bấm **Commit changes**.

Sửa file đã có: mở file, bấm biểu tượng cây bút, sửa, rồi bấm **Commit changes**.
Lấy bản mới nhất về máy: bấm **Code → Download ZIP**.

Lưu ý:
- GitHub web chỉ cho up file **dưới 25 MB**. Vì vậy dữ liệu gốc được up ở dạng nén `.csv.gz` (code đọc thẳng được).
  Repo đã có sẵn `data/articles_clean.csv.gz` (bản nén của dữ liệu đã xử lý, code tự đọc), `data/X_tfidf.npz`,
  `data/X_doc2vec.npy` và `results/models/doc2vec.model`, nên tải về là dùng được ngay, không cần chạy lại bước 1–3.
- **Không bao giờ** up file `.env` (chứa API key Gemini).
- Notebook: trước khi up chọn **Kernel → Restart & Clear Output** cho file nhẹ.

## Cách chạy

Cài một lần: `pip install -r requirements.txt`. Muốn có tên chủ đề bằng Gemini thì tạo file `.env` từ `.env.example`
rồi điền `GEMINI_API_KEY`.

**Chạy cả đồ án bằng một lệnh**, từ thư mục gốc của repo:

```
python run_pipeline.py
```

Lệnh này xóa mọi kết quả cũ (dữ liệu đã xử lý, vector, mô hình, bảng, hình, tên chủ đề Gemini đã lưu) rồi chạy lại
từng bước theo thứ tự. Không bước nào dùng kết quả của lần chạy trước. Dữ liệu gốc `data/articles_raw.csv.gz` được giữ.

| Bước | File | Tạo ra |
| --- | --- | --- |
| 0. Cào dữ liệu (chỉ khi thêm `--cao`, mất vài giờ) | `src/crawl.py` | `data/articles_raw.csv.gz` |
| 1. Tiền xử lý | `src/preprocess.py` | `data/articles_clean.csv`, `results/tables/preprocess_steps.csv` |
| 2. Thống kê mô tả | `src/eda.py` | `results/tables/eda_*.csv`, `results/figures/eda_*.png` |
| 3. Vector hóa | `src/features.py` | `data/X_tfidf.npz`, `data/X_doc2vec.npy` |
| 4. SBERT: **pipeline dừng**, chạy trên Colab rồi chép `X_sbert.npy` vào `data/` | xem `HUONG_DAN_Tri.md` | `data/X_sbert.npy` |
| 5. Chọn số cụm k (tự động) và tham số HDBSCAN | `src/select_k.py` | `sweep_k.csv`, `k_best.json`, `hdbscan_params.csv`, `sweep_k.png` |
| 6. So sánh và đánh giá mô hình | `src/compare_models.py` | `comparison.csv`, `comparison_all_runs.csv`, mô hình trong `results/models/` |
| 7. Đặt tên chủ đề, word cloud, nhãn mờ | `src/labeling.py` | `topics.csv`, `topics_detail.md`, `doc_topics.csv`, hình |
| 8. Theo thời gian, theo báo, đối chiếu chuyên mục | `src/analysis.py` | `topic_trend.csv`, `source_chi2.csv`, `topic_by_category.csv`, hình |
| 9. Nội dung theo quý | `src/timeline.py` | `timeline_quarter.csv`, `timeline.md`, `timeline_overall.png` |
| 10. App | `app/streamlit_app.py` | mở http://localhost:8501 |

Tùy chọn:

```
python run_pipeline.py --cao            # cào lại dữ liệu từ đầu rồi chạy tiếp
python run_pipeline.py --truyen-thong   # chỉ phần chung (bước 1-3, 5-6 không có SBERT, HDBSCAN, BERTopic), dừng trước phần của Trí và Quân
python run_pipeline.py --khong-sbert    # chạy thử, bỏ SBERT/BERTopic, không dừng chờ Colab
python run_pipeline.py --khong-gemini   # tên chủ đề tạm = 3 từ khóa đầu, không tóm tắt theo quý
python run_pipeline.py --khong-app      # không mở app ở cuối
```

Ở bước 4, pipeline kiểm tra `X_sbert.npy` có đúng số dòng với `articles_clean.csv` vừa tạo và mới hơn file đó không;
file cũ sẽ bị từ chối. BERTopic cần gói `bertopic` trên máy chạy pipeline; thiếu thì bỏ qua và báo trong log.

Số cụm k: `models.k_best: auto` trong config nghĩa là lấy k do bước 5 chọn trên dữ liệu hiện tại
(k nhỏ nhất có C_v trung bình cách đỉnh dưới 0,01). Ghi một số cụ thể để cố định k.

Mỗi bước vẫn chạy riêng được bằng `python -m src.<tên file>` khi các bước trước đã có kết quả.
Chạy test: `python -m pytest -q`.

## Quy ước chung

- Mọi bước sau bước 1 đều đọc `data/articles_clean.csv` (cột `text_clean`). Không ai tự làm sạch dữ liệu lại.
- Mọi mô hình được chấm bằng các hàm trong `src/evaluate.py` (đã viết sẵn).
- Mọi tham số lấy từ `configs/config.yaml`.
