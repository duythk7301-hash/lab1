from pathlib import Path

from src.train import train_project


def test_end_to_end_training_on_demo_data(tmp_path):
    root = Path(__file__).resolve().parents[1]
    bundle = train_project(
        str(root / "data" / "sample_emails.csv"),
        str(tmp_path / "results"),
        str(tmp_path / "models"),
    )
    assert bundle["model_name"] in {
        "Logistic Regression (tự cài đặt)", "Multinomial Naive Bayes (tự cài đặt)", "Linear SVM (tự cài đặt)"
    }
    assert (tmp_path / "models" / "spam_email_model.joblib").exists()
    assert (tmp_path / "results" / "confusion_matrix.png").exists()
    assert 0 <= bundle["test_metrics"]["f1_score"] <= 1
