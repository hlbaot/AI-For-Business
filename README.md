# AI for Business — Phân tích bình luận về du học Nhật Bản

Bản dùng trong báo cáo và slide lấy từ bộ `update_30_11`. Dữ liệu gồm **544 bình luận tiếng Việt từ 109 video YouTube**, với 414 bình luận Preparation, 65 Purpose và 65 Motivation.

## Chạy phân tích

Từ thư mục gốc của repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r study_japan_cleaned/requirements.txt
python main.py
```

[File raw trong repo](study_japan_cleaned/data/RAW_YOUTUBE_CRAWLED_3136_FUNNEL.csv) gồm 3.136 dòng đã có quyết định giữ/loại. Code đối chiếu 544 dòng giữ lại với [CSV chuẩn](study_japan_cleaned/data/study_in_japan_input.csv) để lấy nhãn và các từ đã tách. Khi chạy, code tạo thư mục `study_japan_cleaned/outputs/` và ghi bộ đã lọc, bảng kiểm tra 3.136 dòng và kết quả TF-IDF/LDA.

Thêm `--clean-only` vào lệnh trên để chỉ xuất dữ liệu đã lọc và bảng kiểm tra. Dùng `--input` để chỉ định một đường dẫn CSV khác khi cần.

## Kết quả và báo cáo

- `tfidf_results_final.csv` gồm 45 dòng xếp hạng cho toàn bộ dữ liệu và ba nhóm nhãn.
- `lda_evaluation.csv` đánh giá K từ 2 đến 6. Mô hình K = 3 cho ba chủ đề với 224, 172 và 148 bình luận. Từ khóa và xác suất từng bình luận nằm trong `lda_topic_keywords.csv` và `lda_document_topics.csv`.
- [Báo cáo Word của bộ 544 dòng](outputs/study-japan-report/AI_GROUP_6.docx) và [mẫu kiểm tra thủ công 50 bình luận](study_japan_cleaned/data/MANUAL_VALIDATION_50.csv).

Bộ chuẩn giữ đúng các dòng đã dùng trên slide. Hai dòng `JP_0234` và `JP_0251` được đánh dấu nhiễu trong mẫu kiểm tra thủ công. Khi tổng hợp LDA, `JP_0501` có xác suất bằng nhau ở cả ba chủ đề và được tính vào Topic 0 theo thứ tự của mô hình.

## Orange và Word Cloud

Bốn [ảnh Word Cloud cập nhật ngày 03/12](study_japan_cleaned/orange/wordclouds/) tương ứng với Hình 7–10 trong báo cáo Word. CSV và [tệp TAB của Orange](study_japan_cleaned/orange/ORANGE_STUDY_IN_JAPAN_FINAL.tab) khớp 544 ID, nhãn và văn bản tách từ của bộ phân tích.

[Workflow Orange](study_japan_cleaned/orange/Text_Analysis_Study_In_Japan_FINAL.ows) và [bảng tần suất top 20](study_japan_cleaned/orange/orange_top20_words.csv) là bản lưu của lần xuất trước. Khi mở workflow bằng Orange Text Mining, chọn lại tệp TAB trong widget File nếu được yêu cầu. Cấu hình lọc dùng để xuất bốn ảnh cập nhật chưa có trong repo.

## Kết quả phiên bản cũ

`results/study_japan/`, notebook cũ và báo cáo `AI GROUP - Bố cục Word Cloud.docx` thuộc phiên bản 270 bình luận. Nếu cần chạy lại luồng xử lý dữ liệu thô của phiên bản cũ, cài `requirements.txt` ở gốc và dùng `python main.py --legacy --help` để xem các tùy chọn.
