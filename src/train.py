"""Huấn luyện, tuning trên validation và đánh giá test đúng một lần."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.dataset import load_dataset
from src.evaluate import save_evaluation
from src.modeling import build_feature_transformer, get_model_scores, model_candidates


def _metrics_for_predictions(y_true, prediction, scores) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1_score": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def train_project(data_path, output_dir="results", model_dir="models"):
    data = load_dataset(data_path)
    features = data.drop(columns=["label"])
    labels = data["label"].astype(int)
    if labels.value_counts().min() < 5:
        raise ValueError("Cần tối thiểu 5 email cho mỗi lớp để chia train/validation/test.")

    # 70% train, 15% validation, 15% test; test được giữ riêng đến đánh giá cuối.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        features, labels, test_size=0.15, random_state=42, stratify=labels
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val,
        y_train_val,
        test_size=(0.15 / 0.85),
        random_state=42,
        stratify=y_train_val,
    )

    # Chỉ học vocabulary/scaler từ train trong giai đoạn chọn mô hình.
    validation_transformer = build_feature_transformer()
    X_train_matrix = validation_transformer.fit_transform(X_train, y_train)
    X_validation_matrix = validation_transformer.transform(X_validation)

    tuning_rows = []
    best_name = None
    best_classifier_template = None
    best_f1 = -1.0
    best_validation_config = None
    family_loss_curves = {}
    validation_results = {}

    for model_name, candidates in model_candidates().items():
        model_rows = []
        for config_number, candidate in enumerate(candidates, start=1):
            print(
                f"[TUNING] {model_name} - cấu hình {config_number}/{len(candidates)}",
                flush=True,
            )
            classifier = clone(candidate)
            classifier.fit(X_train_matrix, y_train)
            prediction = classifier.predict(X_validation_matrix)
            scores = get_model_scores(classifier, X_validation_matrix)
            metrics = _metrics_for_predictions(y_validation, prediction, scores)
            row = {"model": model_name, "configuration": config_number, **metrics}
            tuning_rows.append(row)
            model_rows.append(row)

            if hasattr(classifier, "loss_curve_"):
                previous = family_loss_curves.get(model_name)
                if previous is None or metrics["f1_score"] > previous["f1_score"]:
                    family_loss_curves[model_name] = {
                        "f1_score": metrics["f1_score"],
                        "loss": list(classifier.loss_curve_),
                        "configuration": config_number,
                    }

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_name = model_name
                best_classifier_template = clone(candidate)
                best_validation_config = config_number

        validation_results[model_name] = max(model_rows, key=lambda row: row["f1_score"])

    if best_classifier_template is None:
        raise RuntimeError("Không huấn luyện được mô hình nào.")

    # Tái sử dụng cùng không gian đặc trưng đã học từ Train; nối Train và Validation
    # sau khi cả hai đã được biến đổi bằng cùng vocabulary/scaler, tránh fit lại tốn thời gian.
    from scipy import sparse
    X_train_val_matrix = sparse.vstack(
        [X_train_matrix, X_validation_matrix], format="csr"
    )
    y_train_val_ordered = pd.concat([y_train, y_validation], ignore_index=True)
    final_classifier = clone(best_classifier_template)
    final_classifier.fit(X_train_val_matrix, y_train_val_ordered)
    final_pipeline = Pipeline(
        [("features", validation_transformer), ("classifier", final_classifier)]
    )

    test_scores = get_model_scores(final_pipeline, X_test)
    test_prediction = final_pipeline.predict(X_test)
    test_metrics = _metrics_for_predictions(y_test, test_prediction, test_scores)

    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_pipeline,
        "model_name": best_name,
        "implementation": "Thuật toán tự cài đặt bằng NumPy/SciPy",
        "label_mapping": {0: "Ham / Not Spam", 1: "Spam"},
        "validation_results": validation_results,
        "test_metrics": test_metrics,
        "selected_configuration": best_validation_config,
        "feature_description": "TF-IDF subject + TF-IDF body + 10 metadata features",
        "training_rows": int(len(X_train_val)),
    }
    joblib.dump(bundle, model_path / "spam_email_model.joblib")

    result_path = Path(output_dir)
    result_path.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "selected_model": best_name,
        "selected_configuration": best_validation_config,
        "implementation": "Thuật toán tự cài đặt bằng NumPy/SciPy",
        "validation_results": validation_results,
        "tuning_results": tuning_rows,
        "test_metrics": test_metrics,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "random_state": 42,
        "number_of_emails_after_cleaning": int(len(data)),
        "class_distribution": {
            "0": int((labels == 0).sum()),
            "1": int((labels == 1).sum()),
        },
        "test_class_distribution": {
            "0": int((y_test == 0).sum()),
            "1": int((y_test == 1).sum()),
        },
    }
    (result_path / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(tuning_rows).to_csv(
        result_path / "tuning_results.csv", index=False, encoding="utf-8-sig"
    )
    save_evaluation(final_pipeline, X_test, y_test, result_path)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for model_name, entry in family_loss_curves.items():
        if "Logistic Regression" not in model_name and "Linear SVM" not in model_name:
            continue
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(range(1, len(entry["loss"]) + 1), entry["loss"])
        axis.set_xlabel("Vòng lặp")
        axis.set_ylabel("Loss / Objective")
        axis.set_title(f"Đường tối ưu - {model_name}")
        axis.grid(alpha=0.25)
        figure.tight_layout()
        filename = "loss_logistic_regression.png" if "Logistic Regression" in model_name else "loss_linear_svm.png"
        figure.savefig(result_path / filename, dpi=160)
        plt.close(figure)

    # So sánh F1 trên validation của mô hình tốt nhất trong từng nhóm.
    names = list(validation_results)
    f1_values = [validation_results[name]["f1_score"] for name in names]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(names, f1_values)
    axis.set_xlim(0, 1)
    axis.set_xlabel("F1-score trên Validation")
    axis.set_title("So sánh mô hình trên Validation")
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(result_path / "validation_f1_comparison.png", dpi=160)
    plt.close(figure)

    print(f"\n[MODEL] {best_name} (cấu hình {best_validation_config})")
    print(f"[TEST] {test_metrics}")
    print(f"[SAVED] {model_path / 'spam_email_model.joblib'}")
    print(f"[SAVED] {result_path}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại email Spam.")
    parser.add_argument("--data", default="data/raw/CEAS_08.csv", help="Đường dẫn CSV dữ liệu")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()
    train_project(args.data, args.output_dir, args.model_dir)


if __name__ == "__main__":
    main()
