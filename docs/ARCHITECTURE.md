# Kiến trúc hệ thống

```mermaid
flowchart TD
 A[CEAS_08.csv] --> B[Chuẩn hóa dữ liệu và nhãn]
 B --> C[Tiền xử lý subject/body]
 C --> D[TF-IDF Subject]
 C --> E[TF-IDF Body]
 B --> F[Đặc trưng metadata: sender/receiver/URL/độ dài/ký tự]
 D --> G[Nối ma trận đặc trưng]
 E --> G
 F --> G
 G --> H[Logistic Regression tự cài đặt]
 G --> I[Multinomial Naive Bayes tự cài đặt]
 G --> J[Linear SVM tự cài đặt]
 H --> K[Soft Voting Ensemble tự cài đặt]
 I --> K
 H --> L[Tuning trên Validation]
 I --> L
 J --> L
 K --> L
 L --> M[Chọn F1 cao nhất]
 M --> N[Fit lại trên Train + Validation]
 N --> O[Đánh giá Test một lần]
 O --> P[Metrics/ROC/PR/Confusion Matrix/Phân tích lỗi]
 N --> Q[Model joblib]
 Q --> R[Streamlit dự đoán đơn/lô]
```

## Các thành phần

- `src/dataset.py`: đọc CSV, chuẩn hóa tên cột, nhãn, xử lý giá trị thiếu và bản ghi rỗng/trùng.
- `src/preprocessing.py`: làm sạch HTML, URL/email, dấu câu và stop words.
- `src/features.py`: tạo 10 đặc trưng metadata không âm; có hỗ trợ domain người gửi/người nhận và số URL dạng số hoặc dạng chuỗi.
- `src/manual_models.py`: tự cài đặt Logistic Regression, Multinomial Naive Bayes, Linear SVM và Soft Voting Ensemble bằng NumPy/SciPy.
- `src/modeling.py`: kết hợp TF-IDF subject/body, metadata và cấu hình tuning.
- `src/train.py`: chia Train/Validation/Test, tuning trên validation, fit lại trên Train + Validation và đánh giá test.
- `src/evaluate.py`: xuất metrics, biểu đồ, dự đoán test và danh sách lỗi FP/FN.
- `src/predict.py`, `app.py`: nạp model và dự đoán email đơn/lô.

## Ranh giới giữa thuật toán tự viết và thư viện

Các phép tính chính của bốn bộ phân loại được triển khai trong `src/manual_models.py`. Không sử dụng estimator có sẵn `LogisticRegression`, `MultinomialNB` hoặc `LinearSVC` để huấn luyện. Scikit-learn được sử dụng cho các tiện ích như `TfidfVectorizer`, `ColumnTransformer`, `Pipeline`, `train_test_split`, metric và giao diện `BaseEstimator` để clone cấu hình. Việc kế thừa `BaseEstimator` không thay thế phần cài đặt thuật toán.

## Ngăn rò rỉ dữ liệu

- Dữ liệu được chia có phân tầng thành 70% Train, 15% Validation và 15% Test.
- Vocabulary TF-IDF và scaler chỉ được học từ Train trong giai đoạn so sánh cấu hình.
- Cấu hình được chọn theo F1 trên Validation.
- Classifier được fit lại trên ma trận Train + Validation; vocabulary/scaler tiếp tục giữ nguyên trạng thái đã fit từ Train để nhất quán với giai đoạn validation.
- Tập Test không được dùng để chọn mô hình hoặc tham số.
