import numpy as np
from scipy import sparse
from sklearn.base import clone

from src.manual_models import (
    LinearSVMManual,
    LogisticRegressionGD,
    ManualSoftVotingEnsemble,
    MultinomialNBManual,
)


def _tiny_data():
    X = sparse.csr_matrix(
        [
            [2.0, 0.0, 0.0],
            [1.0, 0.0, 0.1],
            [0.0, 2.0, 0.0],
            [0.0, 1.0, 0.2],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    y = np.array([1, 1, 0, 0, 1, 0])
    return X, y


def test_manual_models_fit_and_predict_binary_labels():
    X, y = _tiny_data()
    models = [
        LogisticRegressionGD(epochs=20),
        MultinomialNBManual(alpha=0.5),
        LinearSVMManual(epochs=20),
        ManualSoftVotingEnsemble(lr_epochs=20),
    ]
    for model in models:
        fitted = clone(model).fit(X, y)
        predictions = fitted.predict(X)
        assert set(np.unique(predictions)).issubset({0, 1})
        assert predictions.shape == y.shape


def test_manual_nb_rejects_negative_features():
    X, y = _tiny_data()
    X = X.tolil()
    X[0, 2] = -1.0
    try:
        MultinomialNBManual().fit(X.tocsr(), y)
    except ValueError as error:
        assert "không âm" in str(error)
    else:
        raise AssertionError("Naive Bayes cần từ chối đặc trưng âm.")
