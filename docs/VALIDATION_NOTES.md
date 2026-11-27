# Ghi chú kiểm thử và xác nhận

## Kết quả kiểm tra phiên bản đóng gói

- [x] Biên dịch cú pháp `app.py`, `src/` và `scripts/`.
- [x] Kiểm thử tự động: **10 passed** bằng `python -m pytest -q`.
- [x] Smoke-test pipeline trên `data/sample_emails.csv` (nằm trong bộ test huấn luyện).
- [x] Chạy EDA trên CEAS_08.
- [x] Huấn luyện trên CEAS_08 đầy đủ (39.154 email).
- [x] Nạp lại `models/spam_email_model.joblib` và dự đoán một email.
- [x] Dự đoán CSV theo lô từ `data/sample_inference.csv` (4 dòng).
- [x] Tạo metrics, classification report, confusion matrix, ROC, PR curve, loss/objective curves, top features và danh sách email phân loại sai.
- [ ] Kiểm tra tương tác giao diện Streamlit trên máy người dùng bằng `streamlit run app.py`.

## Kết quả thực nghiệm đã tạo

Mô hình được chọn: **Linear SVM (tự cài đặt)**, cấu hình 1 theo F1-score Validation. Kết quả Test: Accuracy **0.9707**, Precision **0.9793**, Recall **0.9680**, F1-score **0.9736**, ROC-AUC **0.9879**. Các chỉ số và ma trận nhầm lẫn chi tiết được ghi trong `results/metrics.json` và `docs/BAO_CAO_KET_QUA.md`.

## Giới hạn kiểm thử

- Giao diện Streamlit cần được người dùng mở và tương tác trên máy cá nhân; kiểm thử tự động không thay thế kiểm thử giao diện.
- Kết quả chỉ có hiệu lực cho corpus CEAS_08 và cách chia dữ liệu của lần chạy này.
- SVM không cung cấp xác suất; ứng dụng chỉ hiển thị nhãn dự đoán khi mô hình SVM được chọn.
- Các chỉ số từ dữ liệu demo chỉ phục vụ smoke-test, không dùng làm kết quả báo cáo.
