"""Xuất chỉ số, biểu đồ và danh sách email phân loại sai."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
)

from src.modeling import get_model_scores


def save_evaluation(model, X_test, y_test, output_dir: str | Path) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prediction = np.asarray(model.predict(X_test), dtype=int)
    scores = get_model_scores(model, X_test)

    report = classification_report(
        y_test,
        prediction,
        labels=[0, 1],
        target_names=["Ham / Not Spam", "Spam"],
        output_dict=True,
        zero_division=0,
    )
    (output / "classification_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=["Ham", "Spam"]).plot(
        ax=axis, cmap="Blues", colorbar=False
    )
    axis.set_title("Confusion Matrix - Test Set")
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, scores, ax=axis)
    axis.set_title("ROC Curve - Test Set")
    figure.tight_layout()
    figure.savefig(output / "roc_curve.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axis)
    axis.set_title("Precision-Recall Curve - Test Set")
    figure.tight_layout()
    figure.savefig(output / "precision_recall_curve.png", dpi=160)
    plt.close(figure)

    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "loss_curve_"):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(range(1, len(classifier.loss_curve_) + 1), classifier.loss_curve_)
        axis.set_xlabel("Vòng lặp")
        axis.set_ylabel("Loss / Objective")
        axis.set_title("Quá trình tối ưu của mô hình được chọn")
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output / "training_loss_curve.png", dpi=160)
        plt.close(figure)

    prediction_table = X_test[
        [column for column in ("subject", "body", "sender", "receiver") if column in X_test]
    ].copy()
    prediction_table["actual_label"] = np.asarray(y_test, dtype=int)
    prediction_table["predicted_label"] = prediction
    prediction_table["error_type"] = [
        "TP" if actual == 1 and predicted == 1 else
        "TN" if actual == 0 and predicted == 0 else
        "FP" if actual == 0 and predicted == 1 else "FN"
        for actual, predicted in zip(prediction_table["actual_label"], prediction)
    ]
    prediction_table.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")
    prediction_table[prediction_table["error_type"].isin(["FP", "FN"])].to_csv(
        output / "misclassified_emails.csv", index=False, encoding="utf-8-sig"
    )

    # Xuất các đặc trưng có trọng số lớn nhất nếu bộ phân loại cung cấp trọng số.
    try:
        feature_names = model.named_steps["features"].get_feature_names_out()
        if hasattr(classifier, "feature_log_prob_"):
            importance = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        elif hasattr(classifier, "feature_importance_"):
            importance = classifier.feature_importance_
        elif hasattr(classifier, "coef_"):
            importance = np.asarray(classifier.coef_).ravel()
        else:
            importance = None

        if importance is not None and len(feature_names) == len(importance):
            importance = np.asarray(importance).ravel()
            order = np.argsort(importance)
            ham_rows = [(str(feature_names[index]), float(importance[index]), "Ham") for index in order[:20]]
            spam_rows = [
                (str(feature_names[index]), float(importance[index]), "Spam")
                for index in order[-20:][::-1]
            ]
            pd.DataFrame(
                ham_rows + spam_rows,
                columns=["feature", "importance_score", "class_association"],
            ).to_csv(output / "top_features.csv", index=False, encoding="utf-8-sig")
    except (AttributeError, ValueError, TypeError) as error:
        print(f"[WARN] Không thể xuất top_features.csv: {error}")

    return report
