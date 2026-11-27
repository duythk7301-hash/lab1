# Các quyết định thiết kế và đối chiếu bài tham khảo

Dự án được triển khai độc lập dựa trên đề bài phân loại email spam. Những nội dung dưới đây mô tả quyết định thiết kế của dự án, không phải khẳng định sao chép mã nguồn dự án tham khảo.

| Chủ đề | Quyết định trong dự án | Lý do |
|---|---|---|
| Tiền xử lý | Chuẩn hóa HTML, URL/email, chữ thường, dấu câu và stop words; giữ từ phủ định | Giảm nhiễu nhưng tránh xóa một số từ có thể đảo nghĩa |
| Đặc trưng văn bản | TF-IDF riêng cho Subject và Body, unigram + bigram | Giữ vai trò khác nhau giữa tiêu đề và nội dung |
| Đặc trưng metadata | 10 đặc trưng về độ dài, URL, dấu đặc biệt, chữ hoa và domain người gửi/người nhận | Bổ sung thông tin ngoài nội dung từ vựng |
| Logistic Regression | Tự viết sigmoid, BCE, Gradient Descent và L2 | Thể hiện rõ quá trình tối ưu tham số |
| Naive Bayes | Tự tính prior, likelihood và Laplace smoothing | Thể hiện trực tiếp định lý Bayes và giả định độc lập có điều kiện |
| Linear SVM | Tự viết hinge loss, L2 và batch subgradient descent | Minh họa bài toán tối ưu margin tuyến tính |
| Ensemble | Tự kết hợp xác suất Logistic Regression và Naive Bayes bằng Soft Voting | Thử nghiệm ensemble mà không dùng classifier dựng sẵn |
| Tuning | So sánh nhiều cấu hình trên Validation | Chọn tham số mà không dùng test để tối ưu |
| Đánh giá | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix và PR curve | Phân tích hiệu quả tổng thể và hai nhóm lỗi FP/FN |
| Triển khai | Lưu pipeline có thể nạp lại và dùng trong Streamlit | Tách huấn luyện khỏi suy luận |

Scikit-learn được dùng cho TF-IDF, chia tập, pipeline, metric và tương thích cấu hình. Các thuật toán phân loại chính được tự cài đặt trong `src/manual_models.py`.
