import pandas as pd

from src.predict import predict_dataframe


class DummyModel:
    def predict(self, frame):
        return [1 if "prize" in body.lower() else 0 for body in frame["body"]]



def test_batch_prediction_keeps_rows_aligned():
    bundle = {"model": DummyModel(), "model_name": "test"}
    source = pd.DataFrame({"subject": ["A", "B"], "body": ["meeting notes", "claim a prize"]})
    result = predict_dataframe(source, bundle)
    assert result["prediction"].tolist() == [0, 1]
    assert result["prediction_label"].tolist() == ["NOT SPAM", "SPAM"]
