"""Nạp mô hình và dự đoán một email hoặc một tệp CSV."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_model(model_path: str | Path = "models/spam_email_model.joblib") -> dict:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có mô hình tại {path}. Hãy huấn luyện trước bằng: python -m src.train"
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Tệp mô hình không đúng định dạng: {path}")
    return bundle


def predict_email(
    subject: str,
    body: str,
    bundle: dict | None = None,
    sender: str = "",
    receiver: str = "",
) -> dict:
    bundle = bundle or load_model()
    frame = pd.DataFrame(
        [{
            "subject": subject or "",
            "body": body or "",
            "sender": sender or "",
            "receiver": receiver or "",
            "urls": "",
        }]
    )
    model = bundle["model"]
    label = int(model.predict(frame)[0])
    result = {
        "label": label,
        "class_name": "SPAM" if label == 1 else "NOT SPAM",
        "model_name": bundle.get("model_name", "Unknown"),
    }
    # Chỉ hiển thị probability nếu mô hình thực sự có predict_proba.
    if hasattr(model, "predict_proba"):
        result["spam_probability"] = float(model.predict_proba(frame)[0, 1])
    return result


def predict_dataframe(frame: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    bundle = bundle or load_model()
    source = frame.copy()
    source.columns = [str(column).strip().lower() for column in source.columns]
    if "subject" not in source.columns:
        source["subject"] = ""
    body_column = next(
        (column for column in ("body", "email_body", "message", "email", "text", "content") if column in source.columns),
        None,
    )
    if body_column is None:
        raise ValueError("File CSV cần có cột body, message, email hoặc text.")
    source["body"] = source[body_column].fillna("").astype(str)
    source["subject"] = source["subject"].fillna("").astype(str)
    for column in ("sender", "receiver", "urls"):
        if column not in source.columns:
            source[column] = ""
    features = source[["subject", "body", "sender", "receiver", "urls"]]

    labels = np.asarray(bundle["model"].predict(features), dtype=int)
    result = source.copy()
    result["prediction"] = labels
    result["prediction_label"] = pd.Series(labels, index=result.index).map(
        {0: "NOT SPAM", 1: "SPAM"}
    )
    if hasattr(bundle["model"], "predict_proba"):
        result["spam_probability"] = bundle["model"].predict_proba(features)[:, 1]
    return result
