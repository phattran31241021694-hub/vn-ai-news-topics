# Hướng dẫn phần của Quân: đặt tên chủ đề, nhãn mờ, dòng thời gian, phân tích theo báo

Hạn: 15/12 – 20h 17/12. Mục báo cáo: Chương 1; 5.5; 6.3, 6.4, 6.5; Chương 7.

Phần chung (tiền xử lý, vector hóa, chọn k, mô hình, chấm điểm) đã xong; mô hình cuối là NMF trên TF-IDF.
Chỗ của bạn trong code là các file đang báo `NotImplementedError` bên dưới: bạn viết phần ruột, **giữ đúng tên
file, tên hàm và các file đầu ra bắt buộc** ghi trong docstring đầu mỗi file, vì app của Trí đọc các file đó.

## Chỗ bạn viết

| File | Việc | Đầu ra bắt buộc (app đọc) |
| --- | --- | --- |
| `src/labeling.py` | Đặt tên và mô tả chủ đề (Gemini), word cloud, nhãn mờ cho từng bài | `topics.csv`, `doc_topics.csv`, `figures/wordclouds/topic_XX.png` |
| `src/soft_labels.py` | `assign_multi_labels(M, tau, max_labels)`: nhãn mờ theo ngưỡng τ | hàm này (app gọi cho bài mới) |
| `src/analysis.py` | Chủ đề theo thời gian, theo báo, đối chiếu chuyên mục | `topic_share_by_quarter.csv`, `topic_share_by_quarter.png`, `topic_share_by_source.png` |
| `src/timeline.py` | Mỗi quý báo nói gì, tóm tắt bằng Gemini | `timeline.md`, `timeline_overall.png` |
| `configs/config.yaml` | Tham số: mục `labeling`, `soft_labels`, `timeline` | |

Cột tối thiểu của từng bảng ghi trong docstring đầu file. Bạn được thêm cột, thêm bảng, hình cho báo cáo.

## Dữ liệu có sẵn để dùng

- `data/articles_clean.csv`: đọc bằng `src.features.load_articles()`; cột `url, source, title, sapo, published_at,
  month, category, tags, text, text_clean, n_words`.
- `results/models/doc_topic_nmf.npy`: ma trận N bài x K chủ đề, điểm thành viên của NMF (cùng thứ tự với bài).
- `results/models/top_words_nmf.json`: 10 từ khóa mỗi chủ đề.
- `src.evaluate.CTfidf`: lấy từ khóa c-TF-IDF cho từng cụm.
- `src.categories.reference_labels(df, cfg)`: chuyên mục của báo đã gộp; `src.evaluate.external`: NMI, ARI.
- Key Gemini: tạo file `.env` từ `.env.example`, điền `GEMINI_API_KEY`. **Không bao giờ up `.env` lên GitHub.**

## Cách chạy

1. Lấy repo về, cài thư viện (`pip install -r requirements.txt`), rồi chạy phần chung một lần
   (~50 phút, kết quả giống hệt máy nhóm vì cùng seed):

```
python run_pipeline.py --truyen-thong
```

2. Chạy phần của bạn theo thứ tự:

```
python -m src.labeling
python -m src.analysis
python -m src.timeline
```

Khi mọi phần đã xong, `python run_pipeline.py` chạy cả đồ án từ đầu, gồm cả phần của bạn.
Lưu ý: pipeline xóa mọi kết quả cũ trong `results/` trước khi chạy, kể cả file bạn dùng để lưu tên chủ đề Gemini.

## Nội dung báo cáo

- Chương 1: bối cảnh, câu hỏi nghiên cứu, phạm vi dữ liệu (VnExpress, VTV, GenK, 2023–2026).
- 5.5: cách đặt tên chủ đề và cách gán nhãn mờ.
- 6.3: danh sách chủ đề, mô tả, word cloud.
- 6.4: chủ đề theo thời gian, dòng thời gian từng quý.
- 6.5: chủ đề theo báo, đối chiếu chuyên mục.
- Chương 7: kết luận, hạn chế, hướng phát triển.
