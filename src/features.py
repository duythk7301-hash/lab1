"""Feature engineering từ metadata email; không sử dụng nhãn làm đặc trưng."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MaxAbsScaler

_URL_PATTERN = re.compile(r"(?:https?://|www\.)", flags=re.IGNORECASE)
_DOMAIN_PATTERN = re.compile(r"@([\w.-]+)")


class EmailMetadataFeatures(BaseEstimator, TransformerMixin):
    """Trích xuất 10 đặc trưng không âm từ subject/body/sender/receiver/urls."""

    NAMES = [
        "log_body_length",
        "log_subject_length",
        "url_count",
        "exclamation_count",
        "dollar_count",
        "uppercase_ratio",
        "has_sender_domain",
        "sender_domain_length",
        "has_receiver_domain",
        "receiver_domain_length",
    ]

    def fit(self, X: Any, y: Any = None):
        raw = self._extract(X)
        self.scaler_ = MaxAbsScaler()
        self.scaler_.fit(raw)
        self.n_features_in_ = raw.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not hasattr(self, "scaler_"):
            raise RuntimeError("EmailMetadataFeatures cần được fit trước transform.")
        return self.scaler_.transform(self._extract(X))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.NAMES, dtype=object)

    @staticmethod
    def _domain(value: Any) -> str:
        match = _DOMAIN_PATTERN.search(str(value or ""))
        return match.group(1).lower() if match else ""

    @staticmethod
    def _url_count(body: str, urls_value: Any) -> int:
        """Đọc được cả cột urls dạng số đếm (CEAS_08) và dạng URL dạng chữ."""
        count_in_body = len(_URL_PATTERN.findall(body))
        raw = "" if urls_value is None else str(urls_value).strip()
        if not raw or raw.lower() in {"nan", "none", "null"}:
            count_from_column = 0
        else:
            try:
                numeric = float(raw)
                count_from_column = max(0, int(numeric)) if np.isfinite(numeric) else 0
            except ValueError:
                count_from_column = len(_URL_PATTERN.findall(raw))
                if count_from_column == 0 and raw:
                    # Dữ liệu dạng danh sách URL phân tách bằng dấu phẩy/chấm phẩy.
                    count_from_column = len([part for part in re.split(r"[,;\s]+", raw) if part])
        return max(count_in_body, count_from_column)

    @classmethod
    def _extract(cls, X: Any) -> np.ndarray:
        frame = pd.DataFrame(X).copy()
        for column in ("subject", "body", "sender", "receiver", "urls"):
            if column not in frame.columns:
                frame[column] = ""
            frame[column] = frame[column].fillna("").astype(str)

        rows = []
        for row in frame.itertuples(index=False):
            subject = row.subject
            body = row.body
            sender_domain = cls._domain(row.sender)
            receiver_domain = cls._domain(row.receiver)
            letters = [char for char in body if char.isalpha()]
            rows.append(
                [
                    np.log1p(len(body)),
                    np.log1p(len(subject)),
                    cls._url_count(body, row.urls),
                    body.count("!"),
                    body.count("$"),
                    sum(char.isupper() for char in letters) / max(len(letters), 1),
                    int(bool(sender_domain)),
                    len(sender_domain),
                    int(bool(receiver_domain)),
                    len(receiver_domain),
                ]
            )
        return np.asarray(rows, dtype=np.float64)
