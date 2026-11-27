import pandas as pd

from src.dataset import prepare_dataset


def test_prepare_dataset_standardizes_ham_spam_labels():
    frame = pd.DataFrame({
        "Subject": ["Meeting notes", "Claim a prize"],
        "Body": ["Please review the agenda", "You won cash, click now"],
        "Label": ["ham", "spam"],
    })
    result = prepare_dataset(frame)
    assert [c for c in ["subject", "body", "label"] if c in result.columns] == ["subject", "body", "label"]
    assert {"sender", "receiver", "urls"}.issubset(result.columns)
    assert result["label"].tolist() == [0, 1]


def test_prepare_dataset_drops_empty_email_rows():
    frame = pd.DataFrame({
        "subject": ["", "Useful update"],
        "body": ["", "Please see the attached report"],
        "label": [0, 0],
    })
    # A dataset with only one class is rejected by the project by design.
    frame.loc[0, "label"] = 1
    result = prepare_dataset(frame)
    assert len(result) == 1
