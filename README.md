# PHÂN LOẠI EMAIL SPAM BẰNG MACHINE LEARNING

Dự án phân loại email thành **Spam (1)** và **Not Spam / Ham (0)**. Ba thuật toán chính được tự cài đặt bằng **NumPy/SciPy**: Logistic Regression, Multinomial Naive Bayes và Linear SVM. Ngoài ra, dự án có một mô hình Soft Voting Ensemble tự viết để thử kết hợp Logistic Regression và Naive Bayes.

> **Lưu ý quan trọng về tính tự cài đặt:** mã nguồn không gọi các bộ phân loại dựng sẵn `sklearn.linear_model.LogisticRegression`, `sklearn.naive_bayes.MultinomialNB` hoặc `sklearn.svm.LinearSVC` để huấn luyện mô hình chính. Scikit-learn chỉ hỗ trợ TF-IDF, chia dữ liệu, pipeline, đánh giá và giao diện tương thích estimator. Phần công thức và vòng lặp tối ưu của các bộ phân loại nằm trong `src/manual_models.py`.

## 1. Chức năng chính

- Làm sạch văn bản: giải mã HTML, loại thẻ HTML, chuẩn hóa URL/email thành token, chuyển chữ thường, xử lý dấu câu và stop words; giữ lại một số từ phủ định như `no`, `not`, `nor`, `never`.
- Tạo TF-IDF riêng cho tiêu đề (`subject`) và nội dung (`body`), với unigram và bigram.
- Tạo 10 đặc trưng metadata: độ dài subject/body, số URL, số dấu `!`, số ký tự `$`, tỷ lệ chữ hoa, domain người gửi và domain người nhận.
- Tự cài đặt Logistic Regression bằng Sigmoid, Binary Cross-Entropy, Gradient Descent và L2 Regularization.
- Tự cài đặt Multinomial Naive Bayes bằng xác suất tiên nghiệm, likelihood và Laplace smoothing.
- Tự cài đặt Linear SVM bằng hinge loss, L2 và batch subgradient descent.
- Tự cài đặt Soft Voting Ensemble để thử kết hợp xác suất của Logistic Regression và Naive Bayes.
- Tuning nhiều cấu hình trên validation; chọn mô hình dựa trên F1-score.
- Đánh giá bằng Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, ROC Curve, Precision-Recall Curve và danh sách email phân loại sai.
- Cung cấp giao diện Streamlit để dự đoán một email hoặc một tệp CSV.

## 2. Dữ liệu

Dự án mặc định sử dụng `CEAS_08.csv`. Các cột nguồn gồm `sender`, `receiver`, `date`, `subject`, `body`, `label`, `urls`. Mô hình dùng subject, body, sender, receiver và số URL; trường date hiện không được dùng làm đặc trưng.

| Nhãn | Ý nghĩa |
|---:|---|
| 0 | Email hợp lệ (Ham / Not Spam) |
| 1 | Email Spam |

File `data/sample_emails.csv` là dữ liệu demo nhỏ để kiểm tra chương trình. Không sử dụng kết quả trên dữ liệu demo làm kết luận thực nghiệm.

### Tải dữ liệu

```bash
python scripts/download_dataset.py
```

Tệp được lưu tại `data/raw/CEAS_08.csv`. Script tải dữ liệu và kiểm tra SHA-256 trước khi thay thế tệp đích. Vui lòng xem điều khoản/giấy phép tại nguồn dữ liệu trước khi phân phối lại bộ dữ liệu.

Nguồn được ghi nhận trong dự án:
- Zenodo: [Curated Phishing Email Datasets](https://zenodo.org/records/8339691)
- Bản CEAS_08 trên Hugging Face: [aura-phishing-email-corpus](https://huggingface.co/datasets/kudzaiprichard/aura-phishing-email-corpus)

## 3. Cấu trúc thư mục

```text
Spam_Email_Classification_FINAL/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── sample_emails.csv
│   ├── sample_inference.csv
│   └── raw/CEAS_08.csv
├── docs/
│   ├── ARCHITECTURE.md
│   ├── REFERENCE_DECISIONS.md
│   ├── REPORT_TEMPLATE.md
│   ├── BAO_CAO_KET_QUA.md
│   └── VALIDATION_NOTES.md
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Text_Preprocessing_TFIDF.ipynb
│   └── 03_Model_Training_Evaluation.ipynb
├── scripts/
│   ├── download_dataset.py
│   └── run_eda.py
├── src/
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── manual_models.py
│   ├── modeling.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
└── models/, results/      # Tự sinh sau khi train
```

## 4. Cài đặt trên Windows

Mở PowerShell tại thư mục dự án.

**Bước 1 - Tạo môi trường ảo**

```powershell
py -m venv .venv
.venv\Scripts\activate
```

**Bước 2 - Cài thư viện**

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Bước 3 - Chạy kiểm thử tự động**

```powershell
python -m pytest -q
```

**Bước 4 - Chạy thử pipeline trên dữ liệu demo**

```powershell
python -m src.train --data data/sample_emails.csv --output-dir results_demo --model-dir models_demo
```

Dữ liệu mẫu nhỏ chỉ giúp kiểm tra luồng xử lý; các chỉ số trên đó không đại diện cho hiệu năng thực tế.

**Bước 5 - Huấn luyện với dữ liệu CEAS_08**

```powershell
python scripts/download_dataset.py
python scripts/run_eda.py --data data/raw/CEAS_08.csv
python -m src.train --data data/raw/CEAS_08.csv
```

**Bước 6 - Mở giao diện**

```powershell
streamlit run app.py
```

Mở địa chỉ local được in trong Terminal, thường là `http://localhost:8501`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python scripts/download_dataset.py
python scripts/run_eda.py --data data/raw/CEAS_08.csv
python -m src.train --data data/raw/CEAS_08.csv
streamlit run app.py
```

## 5. Quy trình Machine Learning

### 5.1. Tiền xử lý

1. Chuẩn hóa tên cột và nhãn về `0=Ham`, `1=Spam`.
2. Điền chuỗi rỗng cho subject/body/metadata còn thiếu.
3. Loại HTML tags và giải mã HTML entities.
4. Thay URL/email bằng token chung để giảm việc ghi nhớ địa chỉ cụ thể.
5. Chuyển chữ thường, xử lý dấu câu và stop words; giữ lại một số từ phủ định.
6. Loại email rỗng và bản ghi trùng theo subject/body.

### 5.2. Trích xuất đặc trưng

- TF-IDF subject: tối đa 1.500 đặc trưng.
- TF-IDF body: tối đa 7.000 đặc trưng.
- Cả hai dùng unigram/bigram, `min_df=2` và `sublinear_tf=True`.
- Thêm 10 đặc trưng metadata từ subject, body, sender, receiver và urls. Các đặc trưng được co giãn về miền không âm để tương thích với Multinomial Naive Bayes.

### 5.3. Các thuật toán tự cài đặt

| Thuật toán | Ý tưởng cốt lõi | Mã nguồn |
|---|---|---|
| Logistic Regression | Sigmoid, Binary Cross-Entropy, Gradient Descent, L2 | `LogisticRegressionGD` trong `src/manual_models.py` |
| Multinomial Naive Bayes | Prior, likelihood, Laplace smoothing | `MultinomialNBManual` trong `src/manual_models.py` |
| Linear SVM | Hinge loss, L2, batch subgradient descent | `LinearSVMManual` trong `src/manual_models.py` |
| Soft Voting Ensemble | Trung bình có trọng số xác suất của Logistic Regression và Naive Bayes | `ManualSoftVotingEnsemble` trong `src/manual_models.py` |

### 5.4. Chia dữ liệu và chọn mô hình

- Train: 70%.
- Validation: 15%.
- Test: 15%.
- Chia có phân tầng (`stratify`) và `random_state=42`.
- TF-IDF vocabulary và scaler chỉ được fit trên Train trong giai đoạn tuning.
- Chọn cấu hình theo F1-score trên Validation.
- Sau khi chọn cấu hình, fit lại classifier trên ma trận Train + Validation; ma trận này được tạo bởi vocabulary/scaler đã học riêng từ Train.
- Test chỉ được sử dụng ở bước đánh giá cuối cùng.

## 6. Tệp kết quả sau khi huấn luyện

| Tệp | Nội dung |
|---|---|
| `models/spam_email_model.joblib` | Pipeline và classifier đã huấn luyện |
| `results/metrics.json` | Mô hình được chọn, kết quả validation/test và cấu hình tuning |
| `results/tuning_results.csv` | Kết quả từng cấu hình trên validation |
| `results/classification_report.json` | Precision/Recall/F1 theo từng lớp |
| `results/validation_f1_comparison.png` | So sánh F1 của các mô hình trên validation |
| `results/confusion_matrix.png` | Ma trận nhầm lẫn |
| `results/roc_curve.png` | Đường ROC |
| `results/precision_recall_curve.png` | Đường Precision-Recall |
| `results/training_loss_curve.png` | Loss/objective của mô hình cuối nếu có |
| `results/loss_logistic_regression.png` | Đường loss của Logistic Regression tốt nhất theo validation |
| `results/loss_linear_svm.png` | Đường objective của Linear SVM tốt nhất theo validation |
| `results/top_features.csv` | Các đặc trưng có trọng số nổi bật nếu classifier hỗ trợ |
| `results/test_predictions.csv` | Dự đoán trên tập test |
| `results/misclassified_emails.csv` | Các trường hợp False Positive và False Negative |
| `results/eda/` | Thống kê và biểu đồ khám phá dữ liệu |

## 7. Dự đoán bằng Python

```python
from src.predict import predict_email

result = predict_email(
    subject="Important account notice",
    body="Please review the message in your account.",
    sender="Support <support@example.com>",
    receiver="user@example.net",
)
print(result)
```

Dự đoán CSV:

```python
import pandas as pd
from src.predict import predict_dataframe

emails = pd.read_csv("data/sample_inference.csv")
results = predict_dataframe(emails)
results.to_csv("spam_predictions.csv", index=False)
```

SVM chỉ cung cấp decision score, không phải xác suất. Vì vậy giao diện chỉ hiển thị xác suất khi mô hình được chọn có `predict_proba`.

## 8. Giới hạn và lưu ý học thuật

- Kết quả chỉ mô tả hiệu năng trên tập CEAS_08 và cách chia dữ liệu đã nêu; không đảm bảo mô hình tổng quát tốt cho email hiện đại.
- CEAS_08 là corpus cũ; nội dung và chiến thuật spam có thể thay đổi theo thời gian.
- Metadata hiện là các thống kê đơn giản, không phải dịch vụ xác minh uy tín domain/URL.
- Soft Voting là thử nghiệm ensemble; kết quả cần được so sánh bằng validation, không mặc định tốt hơn từng mô hình riêng lẻ.
- `models/` và `results/` được tạo ra khi train và nằm trong `.gitignore` để tránh đẩy nhầm artifact lớn lên GitHub. Có thể giữ chúng trong bản ZIP để tiện kiểm tra tại máy.
- Không dùng kết quả dự đoán làm bộ lọc bảo mật duy nhất; đây là dự án học tập.

## 9. Kiểm thử tự động trên GitHub

Dự án có workflow tại `.github/workflows/tests.yml`. Khi push hoặc tạo pull request, GitHub Actions cài Python, kiểm tra cú pháp và chạy `pytest` tự động.

Hướng dẫn sao chép phiên bản này vào repository hiện tại và đẩy thay đổi được ghi trong `docs/GITHUB_UPDATE_GUIDE.md`.

## 10. Kiểm tra nhanh và khắc phục lỗi

- Nếu báo thiếu `CEAS_08.csv`: chạy `python scripts/download_dataset.py`.
- Nếu báo thiếu model khi mở Streamlit: chạy `python -m src.train --data data/raw/CEAS_08.csv`.
- Nếu cài thư viện lỗi: kiểm tra đã kích hoạt `.venv` và dùng đúng Python trong môi trường ảo.
- Nếu muốn kiểm tra toàn bộ mã nguồn: chạy `python -m pytest -q`.
