"""Dataset loading and schema normalization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "0": 0, "ham": 0, "legitimate": 0, "not spam": 0, "not_spam": 0,
    "1": 1, "spam": 1, "phishing": 1, "junk": 1,
}


def _standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    aliases = {
        "subject": ("subject", "email_subject", "title"),
        "body": ("body", "message", "email", "text", "content", "email_body"),
        "label": ("label", "class", "target", "category", "spam"),
    }
    rename = {}
    for canonical, candidates in aliases.items():
        for candidate in candidates:
            if candidate in frame.columns:
                rename[candidate] = canonical
                break
    frame = frame.rename(columns=rename)
    if "body" not in frame.columns:
        raise ValueError("Không tìm thấy cột nội dung email. Cần cột 'body' hoặc 'text'.")
    if "subject" not in frame.columns:
        frame["subject"] = ""
    if "label" not in frame.columns:
        raise ValueError("Không tìm thấy cột nhãn. Cần cột 'label' (0=ham, 1=spam).")
    return frame


def normalize_labels(series: pd.Series) -> pd.Series:
    """Convert common textual/numeric labels into 0=ham and 1=spam."""
    mapped = series.astype(str).str.strip().str.lower().map(LABEL_MAP)
    numeric = pd.to_numeric(series, errors="coerce")
    mapped = mapped.fillna(numeric)
    invalid = mapped.isna()
    if invalid.any():
        examples = series[invalid].astype(str).head(5).tolist()
        raise ValueError(f"Nhãn không hợp lệ: {examples}. Dùng 0/1 hoặc ham/spam.")
    values = set(mapped.astype(int).unique())
    if not values.issubset({0, 1}) or len(values) != 2:
        raise ValueError("Dataset phải có đủ hai lớp: 0 (email hợp lệ) và 1 (spam).")
    return mapped.astype(int)


def prepare_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a clean DataFrame with subject, body, label columns."""
    frame = _standardize_columns(frame)
    metadata = [c for c in ("sender", "receiver", "urls") if c in frame.columns]
    frame = frame[["subject", "body", *metadata, "label"]].copy()
    frame["subject"] = frame["subject"].fillna("").astype(str)
    frame["body"] = frame["body"].fillna("").astype(str)
    for column in ("sender", "receiver", "urls"):
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)
    frame["label"] = normalize_labels(frame["label"])
    frame = frame[(frame["subject"].str.strip() != "") | (frame["body"].str.strip() != "")]
    frame = frame.drop_duplicates(subset=["subject", "body"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("Không còn email hợp lệ sau khi làm sạch dữ liệu.")
    return frame


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dataset: {path}. Hãy chạy: python scripts/download_dataset.py"
        )
    frame = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    return prepare_dataset(frame)
