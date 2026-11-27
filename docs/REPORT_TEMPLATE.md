# Mẫu báo cáo - Phân loại Email Spam

> Thay các phần trong ngoặc vuông bằng số liệu thực tế của lần chạy cuối. Lấy số liệu từ `results/metrics.json`, `results/classification_report.json` và `results/confusion_matrix.png`; không tự ước lượng hoặc sao chép số liệu từ nguồn khác.

## 1. Mục tiêu

Xây dựng hệ thống phân loại email thành hai lớp: Spam (1) và Ham / Not Spam (0). Hệ thống sử dụng tiền xử lý văn bản, TF-IDF, đặc trưng metadata và các thuật toán phân loại tự cài đặt.

## 2. Mô tả dữ liệu

- Tên bộ dữ liệu: [Tên dataset].
- Nguồn dữ liệu: [Đường dẫn và ngày truy cập].
- Số email sau chuẩn hóa: [Số lượng].
- Số email Ham: [Số lượng].
- Số email Spam: [Số lượng].
- Các trường dữ liệu sử dụng: subject, body, sender, receiver, urls.
- Cách xử lý dữ liệu thiếu và trùng lặp: [Mô tả].

## 3. Tiền xử lý

Mô tả cách loại HTML, chuẩn hóa URL/email, chuyển chữ thường, xử lý dấu câu và stop words. Nêu rõ việc giữ lại các từ phủ định như `no`, `not`, `nor`, `never`.

## 4. Trích xuất đặc trưng

- TF-IDF riêng cho Subject và Body.
- Unigram và bigram; `min_df=2`; `sublinear_tf=True`.
- 10 đặc trưng metadata: log độ dài body/subject, số URL, số dấu `!`, số ký tự `$`, tỷ lệ chữ hoa, domain sender và domain receiver.

## 5. Thuật toán

### 5.1 Logistic Regression tự cài đặt

Mô tả sigmoid, Binary Cross-Entropy, Gradient Descent và L2 Regularization. Nêu learning rate, epochs và hệ số regularization.

### 5.2 Multinomial Naive Bayes tự cài đặt

Mô tả prior, likelihood và Laplace smoothing. Nêu giá trị alpha được chọn.

### 5.3 Linear SVM tự cài đặt

Mô tả hinge loss, L2 và batch subgradient descent. Nêu C, learning rate và epochs.

### 5.4 Soft Voting Ensemble tự cài đặt

Mô tả cách kết hợp xác suất của Logistic Regression và Naive Bayes; nêu trọng số NB được thử nghiệm.

## 6. Thiết kế thực nghiệm

- Train 70%, Validation 15%, Test 15%.
- Stratify theo nhãn; random_state=42.
- So sánh cấu hình trên Validation và chọn theo F1-score.
- Fit lại mô hình đã chọn trên ma trận Train + Validation đã được biến đổi bằng vocabulary/scaler học từ Train.
- Chỉ dùng Test cho đánh giá cuối cùng.

## 7. Kết quả

Chép số liệu từ `results/metrics.json`.

| Mô hình | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | [ ] | [ ] | [ ] | [ ] | [ ] |
| Multinomial Naive Bayes | [ ] | [ ] | [ ] | [ ] | [ ] |
| Linear SVM | [ ] | [ ] | [ ] | [ ] | [ ] |
| Soft Voting Ensemble | [ ] | [ ] | [ ] | [ ] | [ ] |

Chèn ma trận nhầm lẫn, ROC curve và Precision-Recall curve. Giải thích:
- False Positive (FP): email hợp lệ bị dự đoán nhầm thành Spam.
- False Negative (FN): email Spam bị dự đoán nhầm thành email hợp lệ.

## 8. Thảo luận

Phân tích trade-off giữa Precision và Recall, so sánh các mô hình, xem xét ảnh hưởng của mất cân bằng lớp và đọc các email trong `results/misclassified_emails.csv`. Không kết luận rằng ROC-AUC cao có nghĩa là mô hình không mắc lỗi.

## 9. Hạn chế

Nêu giới hạn của corpus, đặc trưng metadata, nguy cơ thay đổi phân phối dữ liệu và việc mô hình chỉ phục vụ mục đích học tập.

## 10. Kết luận

Tóm tắt mô hình được chọn, chỉ số trên tập Test và hướng phát triển dựa trên kết quả đã chạy.
