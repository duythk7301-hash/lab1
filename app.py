"""Giao diện Streamlit để phân loại một email hoặc nhiều email từ CSV."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_model, predict_dataframe, predict_email

st.set_page_config(page_title="Phân loại Email Spam", page_icon="📧", layout="wide")
st.title("📧 Phân loại Email Spam")
st.caption(
    "Phân loại email thành Spam hoặc Not Spam bằng các thuật toán tự cài đặt "
    "và đặc trưng TF-IDF/metadata."
)

MODEL_PATH = Path("models/spam_email_model.joblib")
if not MODEL_PATH.exists():
    st.warning("Chưa tìm thấy mô hình đã huấn luyện. Hãy chạy các lệnh sau tại thư mục dự án:")
    st.code("python scripts/download_dataset.py\npython -m src.train", language="bash")
    st.stop()


@st.cache_resource
def get_bundle():
    return load_model(MODEL_PATH)


bundle = get_bundle()
st.success(f"Mô hình đang sử dụng: {bundle.get('model_name', 'Không xác định')}")
st.caption(bundle.get("implementation", "Thuật toán tự cài đặt bằng NumPy/SciPy"))

single_tab, batch_tab, about_tab = st.tabs(
    ["Phân loại một email", "Phân loại nhiều email (CSV)", "Thông tin mô hình"]
)

with single_tab:
    sender = st.text_input("Người gửi (sender, không bắt buộc)")
    receiver = st.text_input("Người nhận (receiver, không bắt buộc)")
    subject = st.text_input("Tiêu đề email (subject)", placeholder="Ví dụ: Important account notice")
    body = st.text_area("Nội dung email (body)", height=220, placeholder="Dán nội dung email tại đây...")
    if st.button("Phân loại email", type="primary"):
        if not (subject.strip() or body.strip()):
            st.error("Hãy nhập tiêu đề hoặc nội dung email.")
        else:
            result = predict_email(subject, body, bundle, sender=sender, receiver=receiver)
            if result["label"] == 1:
                st.error("Kết quả dự đoán: SPAM")
            else:
                st.success("Kết quả dự đoán: NOT SPAM")
            if "spam_probability" in result:
                st.metric("Điểm xác suất Spam theo mô hình", f"{result['spam_probability']:.1%}")
            st.caption("Đây là kết quả dự đoán học thuật, không phải kết luận bảo mật tuyệt đối.")

with batch_tab:
    st.write("Tệp CSV cần có cột `body` hoặc `text`; `subject`, `sender`, `receiver`, `urls` là tùy chọn.")
    uploaded = st.file_uploader("Chọn tệp CSV", type=["csv"])
    if uploaded is not None:
        try:
            input_frame = pd.read_csv(uploaded, encoding="utf-8-sig")
            st.write(f"Đã đọc {len(input_frame):,} dòng.")
            if st.button("Dự đoán tệp CSV", type="primary"):
                output_frame = predict_dataframe(input_frame, bundle)
                st.dataframe(output_frame.head(100), use_container_width=True)
                st.download_button(
                    "Tải kết quả CSV",
                    data=output_frame.to_csv(index=False).encode("utf-8-sig"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )
        except Exception as error:
            st.error(f"Không thể xử lý tệp CSV: {error}")

with about_tab:
    st.subheader("Quy trình xử lý")
    st.markdown(
        """
        1. Chuẩn hóa cột và nhãn dữ liệu.
        2. Loại HTML, chuẩn hóa URL/email, chữ thường, dấu câu và stop words.
        3. Tạo TF-IDF riêng cho tiêu đề và nội dung email.
        4. Tạo 10 đặc trưng metadata, gồm độ dài, URL, ký tự đặc biệt và domain người gửi/người nhận.
        5. Huấn luyện ba thuật toán tự cài đặt: Logistic Regression, Multinomial Naive Bayes, Linear SVM.
        6. Thử thêm Soft Voting Ensemble được xây dựng từ hai mô hình tự cài đặt.
        7. Chọn cấu hình theo F1-score trên validation; giữ test riêng cho đánh giá cuối.
        """
    )
    st.subheader("Chỉ số đánh giá trên tập test")
    st.json(bundle.get("test_metrics", {}))
    st.subheader("Biểu đồ đánh giá")
    charts = [
        ("validation_f1_comparison.png", "So sánh F1 trên Validation"),
        ("confusion_matrix.png", "Ma trận nhầm lẫn"),
        ("roc_curve.png", "Đường ROC"),
        ("precision_recall_curve.png", "Đường Precision-Recall"),
        ("training_loss_curve.png", "Quá trình tối ưu của mô hình được chọn"),
        ("loss_logistic_regression.png", "Loss - Logistic Regression tự cài đặt"),
        ("loss_linear_svm.png", "Objective - Linear SVM tự cài đặt"),
    ]
    for filename, title in charts:
        chart_path = Path("results") / filename
        if chart_path.exists():
            st.markdown(f"**{title}**")
            st.image(str(chart_path), use_container_width=True)

    important_features = Path("results") / "top_features.csv"
    if important_features.exists():
        st.subheader("Đặc trưng có trọng số nổi bật")
        st.dataframe(pd.read_csv(important_features), use_container_width=True)
