# Hướng dẫn phần của Trí: SBERT, HDBSCAN, BERTopic, app Streamlit

Hạn: 13/12 – 20h 15/12. Mục báo cáo: 2.1.3, 2.4; 5.2.3, 5.3.6; phần SBERT và BERTopic trong 6.1; 6.6.

Phần chung (tiền xử lý, TF-IDF, Doc2Vec, chọn k, mô hình truyền thống, chấm điểm) đã xong. Chỗ của bạn trong code
là các hàm đang báo `NotImplementedError` bên dưới: bạn viết phần ruột, **giữ đúng tên hàm, đầu vào và đầu ra**
như mô tả trong docstring của hàm, thì pipeline tự chạy được phần của bạn và ghép vào bảng so sánh chung.

## Chỗ bạn viết

| File | Hàm | Việc |
| --- | --- | --- |
| `src/features.py` | `build_sbert(texts, cfg)` | Vector SBERT cho từng bài (N x d, chuẩn hóa L2, cùng thứ tự với `articles_clean.csv`) |
| `src/clustering.py` | `run_hdbscan(X_dense, min_cluster_size, umap_cfg, seed)` | UMAP rồi HDBSCAN, trả `(labels, clusterer)` |
| `src/topic_models.py` | `run_bertopic(texts, embeddings, cfg, seed)` | BERTopic trên vector SBERT, trả `(top_words, labels, probs)` |
| `app/streamlit_app.py` | cả file | App demo |
| `configs/config.yaml` | `features.sbert`, `models.hdbscan`, `models.umap`, `models.bertopic` | Tham số của bạn |

Bạn được thêm hàm phụ trong các file trên. Không cần sửa `src/compare_models.py` hay `src/select_k.py`:
hai file này đã gọi sẵn hàm của bạn, chấm điểm (silhouette, C_v, NPMI, NMI, ARI) và ghi vào `comparison.csv`,
`hdbscan_params.csv`. Khi hàm còn báo `NotImplementedError` thì hai file này bỏ qua và ghi "bỏ qua" trong log.

## Cách chạy

1. Lấy repo về, cài thư viện (`pip install -r requirements.txt`), rồi chạy phần chung một lần
   (~50 phút, kết quả giống hệt máy nhóm vì cùng seed):

```
python run_pipeline.py --truyen-thong
```

2. SBERT cần GPU nên chạy trên Google Colab: tải lên Colab cả repo (không kèm `.env`) và file `data/articles_clean.csv`
   vừa tạo, rồi chạy `python -m src.features --only-sbert`. Tải `data/X_sbert.npy` về, chép vào `data/` trên máy.
   File phải đúng số dòng với `articles_clean.csv`, nếu không pipeline sẽ từ chối.
3. Chạy phần mô hình có SBERT, HDBSCAN, BERTopic, rồi mở app:

```
python -m src.select_k
python -m src.compare_models
streamlit run app/streamlit_app.py
```

Khi mọi phần đã xong, `python run_pipeline.py` chạy cả đồ án từ đầu (pipeline dừng ở bước SBERT, chờ chép
`X_sbert.npy` rồi bấm Enter).

Không up `X_sbert.npy`, `articles_clean.csv` (bản không nén) hay `.env` lên GitHub.

## App

App chỉ đọc file đã lưu, không huấn luyện lại. Các file có sẵn được liệt kê ở đầu `app/streamlit_app.py`
(mô hình NMF và bộ vector hóa TF-IDF để dự đoán bài mới, bảng so sánh mô hình, và các bảng, hình do Quân tạo).
Phần nhãn mờ cho bài mới gọi `src.soft_labels.assign_multi_labels` của Quân.

## Nội dung báo cáo

- 2.1.3, 2.4: SBERT, UMAP, HDBSCAN, BERTopic là gì, vì sao chọn.
- 5.2.3: cách tính vector SBERT.
- 5.3.6: cách chạy HDBSCAN và BERTopic, tham số đã chọn và lý do (dựa trên `hdbscan_params.csv`).
- 6.1: các dòng SBERT, HDBSCAN và BERTopic trong `results/tables/comparison.csv`, so với các mô hình truyền thống.
- 6.6: app làm được gì, kèm hình chụp.
