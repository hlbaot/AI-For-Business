# AI for Business — Phân tích bình luận về du học Nhật Bản

Bản dùng trong báo cáo và slide lấy từ bộ `update_30_11`. Dữ liệu gồm **544 bình luận tiếng Việt từ 109 video YouTube**, với 414 bình luận Preparation, 65 Purpose và 65 Motivation.

## Chạy phân tích

Từ thư mục gốc của repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r study_japan_cleaned/requirements.txt
python main.py --input "/Users/baotoan/Documents/update_30_11/RAW_YOUTUBE_CRAWLED_3136_FUNNEL.csv"
```

File raw gồm 3.136 dòng đã có quyết định giữ/loại. Code đối chiếu 544 dòng giữ lại với [CSV chuẩn](study_japan_cleaned/data/study_in_japan_input.csv) trong repo để lấy nhãn và token đã duyệt. Sau đó, code xuất bộ đã lọc, bảng kiểm tra 3.136 dòng và kết quả TF-IDF/LDA vào [thư mục kết quả](study_japan_cleaned/outputs/). Cách chạy này dùng quyết định đã ghi sẵn trong file raw và dùng bộ tách từ đã lưu trong CSV chuẩn.

Thêm `--clean-only` vào lệnh trên để chỉ xuất dữ liệu đã lọc và bảng kiểm tra. `python main.py` đọc thẳng bộ chuẩn 544 dòng khi bạn đã có sẵn dữ liệu qua sàng lọc.

## Kết quả và báo cáo

- [TF-IDF](study_japan_cleaned/outputs/tfidf_results_final.csv) gồm 45 dòng xếp hạng cho toàn bộ dữ liệu và ba nhóm nhãn.
- [Đánh giá LDA](study_japan_cleaned/outputs/lda_evaluation.csv) gồm K từ 2 đến 6. Mô hình K = 3 cho ba chủ đề với 224, 172 và 148 bình luận. [Từ khóa từng chủ đề](study_japan_cleaned/outputs/lda_topic_keywords.csv) · [Xác suất theo bình luận](study_japan_cleaned/outputs/lda_document_topics.csv)
- [Báo cáo Word của bộ 544 dòng](outputs/study-japan-report/AI_GROUP_6.docx) và [mẫu kiểm tra thủ công 50 bình luận](study_japan_cleaned/data/MANUAL_VALIDATION_50.csv).

Bộ chuẩn giữ đúng các dòng đã dùng trên slide. Hai dòng `JP_0234` và `JP_0251` được đánh dấu nhiễu trong mẫu kiểm tra thủ công. Khi tổng hợp LDA, `JP_0501` có xác suất bằng nhau ở cả ba chủ đề và được tính vào Topic 0 theo thứ tự của mô hình.

## Orange và Word Cloud

Mở [workflow Orange](study_japan_cleaned/orange/Text_Analysis_Study_In_Japan_FINAL.ows) với tiện ích Text Mining. Nếu widget File yêu cầu chọn lại đường dẫn, trỏ đến [tệp TAB](study_japan_cleaned/orange/ORANGE_STUDY_IN_JAPAN_FINAL.tab) trong cùng thư mục. Workflow dùng cột `text_segmented` và có bốn nhánh Word Cloud. [Ảnh Word Cloud](study_japan_cleaned/orange/wordclouds/) · [Tần suất top 20](study_japan_cleaned/orange/orange_top20_words.csv)

## Kết quả phiên bản cũ

`results/study_japan/`, notebook cũ và báo cáo `AI GROUP - Bố cục Word Cloud.docx` thuộc phiên bản 270 bình luận. Nếu cần chạy lại luồng xử lý dữ liệu thô của phiên bản cũ, cài `requirements.txt` ở gốc và dùng `python main.py --legacy --help` để xem các tùy chọn.
