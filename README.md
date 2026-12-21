# Phân cụm và mô hình hóa chủ đề tin tức tiếng Việt về AI

Đồ án cuối kỳ môn Xử lý ngôn ngữ tự nhiên. Dữ liệu là 15.508 bài báo về AI từ VnExpress, VTV, GenK (2023–2026),
cào bằng `src/crawl.py`, lưu ở `data/articles_raw.csv.gz` (bản nén).
Đồ án so sánh 3 cách biểu diễn văn bản (TF-IDF, Doc2Vec, SBERT) với các mô hình phân cụm
và mô hình chủ đề, đặt tên chủ đề cho từng cụm, gán nhãn mờ, phân tích theo thời gian và theo báo, rồi làm một app demo.

## Dùng nhanh (chỉ xem kết quả và app, không cần chạy lại)

Repo đã có sẵn mọi kết quả trong `results/` và model cuối (NMF trên TF-IDF), nên chỉ cần cài thư viện rồi mở app.
Cần Python 3.11 đến 3.13.

```bash
git clone https://github.com/phattran31241021694-hub/vn-ai-news-topics.git
cd vn-ai-news-topics
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Không dùng git thì bấm **Code → Download ZIP** trên trang repo, giải nén, rồi chạy từ dòng `python -m venv .venv`.
App mở ở http://localhost:8501: dán một bài báo để xem chủ đề, khám phá 15 chủ đề, xem nội dung theo quý và bảng so sánh mô hình.
Bảng và hình cho báo cáo nằm sẵn trong `results/tables/` và `results/figures/`.

## Thư mục

```
run_pipeline.py  chạy cả đồ án bằng một lệnh
data/            dữ liệu: articles_raw.csv.gz (dữ liệu gốc), articles_clean.csv.gz (đã xử lý), X_*.np* (vector)
src/             code, mỗi file một bước
results/         bảng kết quả (tables/), hình (figures/), model đã lưu (models/)
app/             app Streamlit
configs/         config.yaml: mọi tham số; category_mapping.csv: gộp chuyên mục của các báo
```

## Ai làm file nào

| Người | Phần | File phụ trách |
| --- | --- | --- |
| My | Dữ liệu, tiền xử lý, biểu diễn | `src/crawl.py`, `src/preprocess.py`, `src/eda.py`, `src/features.py` (TF-IDF, Doc2Vec) |
| Phát | Phân cụm, đánh giá | `src/clustering.py` (K-means, Agglomerative), `src/topic_models.py` (LDA, LSI, HDP, NMF), `src/evaluate.py`, `src/categories.py`, `src/experiments.py`, `src/select_k.py`, `src/compare_models.py` |
| Trí | Học sâu và ứng dụng | `build_sbert` (`src/features.py`), `run_hdbscan` (`src/clustering.py`, chỉ trên SBERT), `run_bertopic` (`src/topic_models.py`), `app/streamlit_app.py` |
| Quân | Chủ đề và phân tích | `src/labeling.py`, `src/soft_labels.py`, `src/analysis.py`, `src/timeline.py` |

Mỗi người chỉ sửa file của mình. Như vậy không ai ghi đè lên bài của người khác.

## Chạy lại toàn bộ đồ án

Chạy lại sẽ **ghi đè** kết quả có sẵn trong `results/`.

Cài một lần: `pip install -r requirements.txt`. Muốn có tên chủ đề bằng Gemini thì tạo file `.env` từ `.env.example`
rồi điền `GEMINI_API_KEY`.

Repo chỉ giữ dữ liệu nén cho nhẹ: `data/articles_raw.csv.gz`, `data/articles_clean.csv.gz`, `data/X_tfidf.npz`.
`data/X_doc2vec.npy` do bước 3 tự tạo; `data/X_sbert.npy` cần tính trên Colab (xem dưới).
Không có `.env` thì `run_pipeline.py` tự chạy như `--khong-gemini`.
**Không up file `.env`** (chứa API key Gemini) lên GitHub.

**SBERT (một lần, trên Google Colab có GPU):** tải lên Colab cả repo (không kèm `.env`) cùng
`data/articles_clean.csv.gz`, chạy `python -m src.features --sbert`, rồi tải `data/X_sbert.npy` về chép vào `data/`.

**Chạy cả đồ án bằng một lệnh**, từ thư mục gốc của repo (cần có `data/X_sbert.npy`):

```
python run_pipeline.py
python run_pipeline.py --khong-gemini   # tên chủ đề tạm = 3 từ khóa đầu, không tóm tắt theo quý
```

| Bước | File | Tạo ra |
| --- | --- | --- |
| 0. Cào dữ liệu (chạy riêng khi cần cào lại, mất vài giờ): `python -m src.crawl` | `src/crawl.py` | `data/articles_raw.csv.gz` |
| 1. Tiền xử lý | `src/preprocess.py` | `data/articles_clean.csv.gz`, `results/tables/preprocess_steps.csv` |
| 2. Thống kê mô tả | `src/eda.py` | `results/tables/eda_*.csv`, `results/figures/eda_*.png` |
| 3. Vector hóa | `src/features.py` | `data/X_tfidf.npz`, `data/X_doc2vec.npy` |
| 4. SBERT: chạy **một lần** trên Colab `python -m src.features --sbert` sau khi có `articles_clean.csv.gz`, chép `X_sbert.npy` vào `data/` | `src/features.py --sbert` | `data/X_sbert.npy` |
| 5. Chọn số cụm k (tự động) và tham số HDBSCAN (trên SBERT) | `src/select_k.py` | `sweep_k.csv`, `k_best.json`, `hdbscan_params.csv`, `sweep_k.png` |
| 6. So sánh và đánh giá mô hình (HDBSCAN chỉ trên SBERT) | `src/compare_models.py` | `comparison.csv`, `comparison_all_runs.csv`, mô hình trong `results/models/` |
| 7. Đặt tên chủ đề, word cloud, nhãn mờ | `src/labeling.py` | `topics.csv`, `topics_detail.md`, `doc_topics.csv`, hình |
| 8. Theo thời gian, theo báo, đối chiếu chuyên mục | `src/analysis.py` | `topic_trend.csv`, `source_chi2.csv`, `topic_by_category.csv`, hình |
| 9. Nội dung theo quý | `src/timeline.py` | `timeline_quarter.csv`, `timeline.md`, `timeline_overall.png` |
| 10. App | `app/streamlit_app.py` | mở http://localhost:8501 |

Số cụm k: bước 5 chọn k nhỏ nhất có C_v trung bình cách đỉnh dưới 0,01 và ghi vào `results/tables/k_best.json`;
bước 6 đọc file này.

Mỗi bước vẫn chạy riêng được bằng `python -m src.<tên file>` khi các bước trước đã có kết quả.

## Quy ước chung

- Mọi bước sau bước 1 đều đọc `data/articles_clean.csv.gz` (cột `text_clean`). Không ai tự làm sạch dữ liệu lại.
- Mọi mô hình được chấm bằng các hàm trong `src/evaluate.py` (đã viết sẵn).
- Mọi tham số lấy từ `configs/config.yaml`.

Kiểm thử: `pip install pytest` rồi `python -m pytest`.
