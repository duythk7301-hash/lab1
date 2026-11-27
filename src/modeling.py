"""Tạo ma trận đặc trưng và danh sách mô hình tự cài đặt."""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.features import EmailMetadataFeatures
from src.manual_models import (
    LinearSVMManual,
    LogisticRegressionGD,
    ManualSoftVotingEnsemble,
    MultinomialNBManual,
)
from src.preprocessing import clean_text

META_COLUMNS = ["subject", "body", "sender", "receiver", "urls"]


def build_feature_transformer() -> ColumnTransformer:
    """TF-IDF riêng cho subject/body và 10 đặc trưng metadata."""
    return ColumnTransformer(
        transformers=[
            (
                "subject_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    max_features=1500,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
                "subject",
            ),
            (
                "body_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    max_features=7000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
                "body",
            ),
            ("email_metadata", EmailMetadataFeatures(), META_COLUMNS),
        ],
        transformer_weights={
            "subject_tfidf": 1.3,
            "body_tfidf": 1.0,
            "email_metadata": 0.35,
        },
    )


def model_candidates() -> dict:
    """Một lưới tuning vừa phải cho ba thuật toán và một ensemble tự viết."""
    return {
        "Logistic Regression (tự cài đặt)": [
            LogisticRegressionGD(learning_rate=rate, epochs=epochs, reg_strength=regularization)
            for rate, epochs, regularization in [
                (0.05, 60, 0.001),
                (0.10, 80, 0.01),
            ]
        ],
        "Multinomial Naive Bayes (tự cài đặt)": [
            MultinomialNBManual(alpha=alpha) for alpha in (0.5, 1.0)
        ],
        "Linear SVM (tự cài đặt)": [
            LinearSVMManual(C=c, epochs=epochs, learning_rate=rate)
            for c, epochs, rate in ((0.1, 60, 0.03), (0.5, 80, 0.02))
        ],
        "Soft Voting Ensemble (tự cài đặt)": [
            ManualSoftVotingEnsemble(nb_weight=0.7, nb_alpha=0.5, lr_epochs=60)
        ],
    }


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([("features", build_feature_transformer()), ("classifier", classifier)])


def get_model_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    return np.asarray(model.predict(X), dtype=float)


def calculate_metrics(model, X, y) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    prediction = model.predict(X)
    scores = get_model_scores(model, X)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1_score": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }
