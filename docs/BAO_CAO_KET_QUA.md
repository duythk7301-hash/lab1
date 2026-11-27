# BÁO CÁO KẾT QUẢ THỰC NGHIỆM - PHÂN LOẠI EMAIL SPAM

**Ngày chạy thực nghiệm:** 27/11/2026  
**Bộ dữ liệu:** CEAS_08.csv có trong gói dự án  
**Phiên bản mô hình:** Logistic Regression, Multinomial Naive Bayes, Linear SVM và Soft Voting Ensemble tự cài đặt bằng NumPy/SciPy

## 1. Mục tiêu

Xây dựng chương trình phân loại email thành hai lớp: Ham / Not Spam (0) và Spam (1). Quy trình gồm chuẩn hóa dữ liệu, tiền xử lý văn bản, trích xuất TF-IDF và metadata, huấn luyện các thuật toán tự cài đặt, chọn mô hình bằng validation và đánh giá cuối trên test.

## 2. Mô tả dữ liệu

- Tổng số email sau chuẩn hóa: **39,154**.
- Ham / Not Spam (0): **17,312** (44.22%).
- Spam (1): **21,842** (55.78%).
- File nguồn có 39.154 dòng; EDA ghi nhận 462 trường `receiver` bị thiếu và 28 trường `subject` bị thiếu. Các trường thiếu được chuẩn hóa thành chuỗi rỗng; các email có body hợp lệ vẫn được giữ lại.
- EDA không phát hiện bản ghi trùng theo cặp `subject` / `body` trong file CEAS_08 này.
- Chia dữ liệu theo tỷ lệ Train 70%, Validation 15%, Test 15%, `random_state=42`, phân tầng theo nhãn. Tập Test gồm 5,874 email: 2,597 Ham và 3,277 Spam.

## 3. Phương pháp

- Làm sạch HTML và HTML entities; chuẩn hóa URL/email thành token; chuyển chữ thường; xử lý dấu câu và stop words tiếng Anh; giữ các từ phủ định thông dụng.
- TF-IDF riêng cho `subject` (tối đa 1.500 đặc trưng) và `body` (tối đa 7.000 đặc trưng), unigram/bigram.
- 10 đặc trưng metadata: log độ dài body/subject, số URL, số dấu chấm than, số ký tự `$`, tỷ lệ chữ hoa, có domain sender, độ dài domain sender, có domain receiver và độ dài domain receiver.
- Ba thuật toán phân loại được tự cài đặt: Logistic Regression (sigmoid + BCE + Gradient Descent + L2), Multinomial Naive Bayes (prior + likelihood + Laplace smoothing), Linear SVM (hinge loss + L2 + batch subgradient).
- Thử nghiệm thêm Soft Voting Ensemble tự viết kết hợp dự đoán xác suất của Logistic Regression và Naive Bayes.
- Tuning trên Validation; chọn theo F1-score. Feature transformer được fit trên Train; classifier cuối được huấn luyện trên ma trận Train + Validation được tạo trong cùng không gian đặc trưng. Test chỉ dùng cho đánh giá cuối.

## 4. Kết quả trên Validation

| Mô hình | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (tự cài đặt) | 0.9573 | 0.9871 | 0.9356 | 0.9607 | 0.9916 |
| Multinomial Naive Bayes (tự cài đặt) | 0.9709 | 0.9987 | 0.9490 | 0.9732 | 0.9990 |
| Linear SVM (tự cài đặt) | 0.9711 | 0.9823 | 0.9655 | 0.9738 | 0.9912 |
| Soft Voting Ensemble (tự cài đặt) | 0.9709 | 0.9987 | 0.9490 | 0.9732 | 0.9985 |

Mô hình được chọn là **Linear SVM (tự cài đặt)**, cấu hình số **1**, vì đạt F1-score Validation cao nhất (**0.9738**). Chênh lệch F1 giữa Linear SVM và Naive Bayes trên Validation khá nhỏ; Naive Bayes có ROC-AUC và Precision cao hơn, trong khi Linear SVM có Recall cao hơn. Việc chọn mô hình trong thí nghiệm này tuân theo tiêu chí F1 đã đặt ra.

## 5. Kết quả cuối trên Test

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 0.9707 |
| Precision | 0.9793 |
| Recall | 0.9680 |
| F1-score | 0.9736 |
| ROC-AUC | 0.9879 |

### Ma trận nhầm lẫn

| Nhãn thực tế / dự đoán | Ham (0) | Spam (1) |
|---|---:|---:|
| Ham (0) | 2,530 (TN) | 67 (FP) |
| Spam (1) | 105 (FN) | 3,172 (TP) |

- **True Negative (TN):** 2,530 email Ham được nhận diện đúng.
- **False Positive (FP):** 67 email Ham bị đánh dấu nhầm là Spam.
- **False Negative (FN):** 105 email Spam bị bỏ sót.
- **True Positive (TP):** 3,172 email Spam được nhận diện đúng.

Mô hình phát hiện đúng 3.172 trên 3.277 email Spam của tập Test. Đồng thời có 67 email Ham bị gắn nhãn nhầm. Đây là các loại lỗi cần cân nhắc khi triển khai hệ thống lọc email.

## 6. Nhận xét

- Linear SVM tự cài đặt đạt F1-score validation cao nhất trong các cấu hình đã thử và được chọn để đánh giá Test.
- Multinomial Naive Bayes đạt Precision và ROC-AUC validation cao hơn trong lần chạy này; Linear SVM có Recall/F1 validation cao hơn một chút. Mô hình tốt nhất phụ thuộc tiêu chí đánh giá và chi phí của FP/FN.
- SVM trong dự án trả về decision score, không phải xác suất đã hiệu chỉnh. Vì vậy ứng dụng không hiển thị `spam_probability` khi SVM là mô hình được chọn.
- ROC-AUC biểu thị khả năng xếp hạng hai lớp trên nhiều ngưỡng; không thay thế Accuracy, Precision, Recall, F1 hay việc đọc confusion matrix.

## 7. Tệp minh chứng

- `results/metrics.json`: kết quả validation, test và cấu hình tuning.
- `results/tuning_results.csv`: kết quả của từng cấu hình.
- `results/classification_report.json`: báo cáo theo lớp.
- `results/validation_f1_comparison.png`: so sánh F1 giữa các mô hình trên validation.
- `results/confusion_matrix.png`, `results/roc_curve.png`, `results/precision_recall_curve.png`: biểu đồ đánh giá.
- `results/loss_logistic_regression.png`, `results/loss_linear_svm.png`: đường loss/objective của các cấu hình tốt nhất theo validation.
- `results/training_loss_curve.png`: đường tối ưu của mô hình cuối được chọn.
- `results/top_features.csv`: các đặc trưng có trọng số nổi bật theo mô hình cuối.
- `results/test_predictions.csv` và `results/misclassified_emails.csv`: kết quả từng email và các trường hợp FP/FN.
- `results/eda/`: thống kê và hình ảnh EDA.

## 8. Giới hạn

CEAS_08 là corpus email cũ, vì vậy kết quả không đảm bảo tổng quát cho email hiện đại hoặc các tổ chức khác. Các metadata hiện tại chỉ là thống kê cơ bản, không xác minh độ uy tín domain, URL hay tệp đính kèm. Tập Test được lấy từ cùng một corpus và cách chia ngẫu nhiên; cần đánh giá trên corpus độc lập hoặc dữ liệu theo thời gian để kiểm tra khả năng tổng quát hóa. Dự án phục vụ học tập, không thay thế hệ thống bảo mật email thực tế.
