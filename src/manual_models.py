"""Các bộ phân loại tự cài đặt bằng NumPy/SciPy, không gọi estimator ML dựng sẵn."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


def _as_csr(X) -> sparse.csr_matrix:
    matrix = sparse.csr_matrix(X, dtype=np.float64)
    if matrix.shape[0] == 0:
        raise ValueError("Không thể huấn luyện mô hình với tập dữ liệu rỗng.")
    return matrix


def _validate_binary_labels(y, n_rows: int) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64).ravel()
    if labels.shape[0] != n_rows:
        raise ValueError("Số nhãn không khớp số dòng dữ liệu.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Các thuật toán cần đủ hai nhãn 0 (Ham) và 1 (Spam).")
    return labels


class LogisticRegressionGD(ClassifierMixin, BaseEstimator):
    """Logistic Regression nhị phân: sigmoid + BCE + Gradient Descent + L2."""

    def __init__(self, learning_rate=0.1, epochs=180, reg_strength=0.001, class_weight="balanced"):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.reg_strength = reg_strength
        self.class_weight = class_weight

    def fit(self, X, y):
        X = _as_csr(X)
        y = _validate_binary_labels(y, X.shape[0]).astype(np.float64)
        if self.learning_rate <= 0 or self.epochs < 1 or self.reg_strength < 0:
            raise ValueError("learning_rate/epochs/reg_strength không hợp lệ.")
        n_rows, n_features = X.shape
        self.classes_ = np.array([0, 1])
        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = 0.0
        weights = np.ones(n_rows, dtype=np.float64)
        if self.class_weight == "balanced":
            counts = np.bincount(y.astype(int), minlength=2)
            weights = np.where(y == 1, n_rows / (2 * counts[1]), n_rows / (2 * counts[0]))
        elif self.class_weight not in (None, "none"):
            raise ValueError("class_weight chỉ hỗ trợ 'balanced' hoặc None.")

        self.loss_curve_ = []
        for _ in range(int(self.epochs)):
            probabilities = expit(X @ self.coef_ + self.intercept_)
            error = (probabilities - y) * weights
            grad_w = np.asarray(X.T @ error).ravel() / n_rows + self.reg_strength * self.coef_
            grad_b = float(error.mean())
            self.coef_ -= self.learning_rate * grad_w
            self.intercept_ -= self.learning_rate * grad_b

            clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
            loss = -np.mean(
                weights * (y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
            ) + 0.5 * self.reg_strength * float(np.dot(self.coef_, self.coef_))
            self.loss_curve_.append(float(loss))
        return self

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(_as_csr(X) @ self.coef_ + self.intercept_).ravel()

    def predict_proba(self, X) -> np.ndarray:
        probability = expit(self.decision_function(X))
        return np.column_stack([1 - probability, probability])

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(np.int64)


class MultinomialNBManual(ClassifierMixin, BaseEstimator):
    """Multinomial Naive Bayes: log-prior + log-likelihood + Laplace smoothing."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def fit(self, X, y):
        X = _as_csr(X)
        y = _validate_binary_labels(y, X.shape[0])
        if self.alpha <= 0:
            raise ValueError("alpha phải lớn hơn 0.")
        if X.nnz and np.any(X.data < 0):
            raise ValueError("Multinomial Naive Bayes yêu cầu đặc trưng không âm.")

        self.classes_ = np.array([0, 1])
        class_counts = np.array([(y == label).sum() for label in self.classes_], dtype=np.float64)
        self.class_log_prior_ = np.log(class_counts / class_counts.sum())
        feature_counts = np.vstack(
            [np.asarray(X[y == label].sum(axis=0)).ravel() for label in self.classes_]
        )
        smoothed_counts = feature_counts + float(self.alpha)
        self.feature_log_prob_ = np.log(
            smoothed_counts / smoothed_counts.sum(axis=1, keepdims=True)
        )
        return self

    def _joint_log_likelihood(self, X) -> np.ndarray:
        X = _as_csr(X)
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict(self, X) -> np.ndarray:
        return self.classes_[self._joint_log_likelihood(X).argmax(axis=1)]

    def predict_proba(self, X) -> np.ndarray:
        joint = self._joint_log_likelihood(X)
        joint = joint - joint.max(axis=1, keepdims=True)
        probabilities = np.exp(joint)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def decision_function(self, X) -> np.ndarray:
        joint = self._joint_log_likelihood(X)
        return joint[:, 1] - joint[:, 0]


class LinearSVMManual(ClassifierMixin, BaseEstimator):
    """Linear SVM: hinge loss + L2, tối ưu bằng batch subgradient descent."""

    def __init__(self, C=0.5, epochs=180, learning_rate=0.03, class_weight="balanced"):
        self.C = C
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.class_weight = class_weight

    def fit(self, X, y):
        X = _as_csr(X)
        labels = _validate_binary_labels(y, X.shape[0])
        y_signed = np.where(labels == 1, 1.0, -1.0)
        if self.C <= 0 or self.learning_rate <= 0 or self.epochs < 1:
            raise ValueError("C/learning_rate/epochs không hợp lệ.")
        n_rows, n_features = X.shape
        self.classes_ = np.array([0, 1])
        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = 0.0
        sample_weight = np.ones(n_rows, dtype=np.float64)
        if self.class_weight == "balanced":
            counts = np.bincount(labels, minlength=2)
            sample_weight = np.where(labels == 1, n_rows / (2 * counts[1]), n_rows / (2 * counts[0]))
        elif self.class_weight not in (None, "none"):
            raise ValueError("class_weight chỉ hỗ trợ 'balanced' hoặc None.")

        self.loss_curve_ = []
        for epoch in range(int(self.epochs)):
            margin = y_signed * (X @ self.coef_ + self.intercept_)
            active = margin < 1
            weighted_y = y_signed[active] * sample_weight[active]
            grad_w = self.coef_ - self.C * np.asarray(X[active].T @ weighted_y).ravel() / n_rows
            grad_b = -self.C * weighted_y.sum() / n_rows
            rate = self.learning_rate / (1 + 0.003 * epoch)
            self.coef_ -= rate * grad_w
            self.intercept_ -= rate * grad_b
            hinge = np.maximum(0, 1 - y_signed * (X @ self.coef_ + self.intercept_))
            objective = 0.5 * float(np.dot(self.coef_, self.coef_)) + self.C * float(
                np.mean(sample_weight * hinge)
            )
            self.loss_curve_.append(objective)
        return self

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(_as_csr(X) @ self.coef_ + self.intercept_).ravel()

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(np.int64)


class ManualSoftVotingEnsemble(ClassifierMixin, BaseEstimator):
    """Ensemble mềm tự viết: trung bình có trọng số Logistic Regression và Naive Bayes."""

    def __init__(self, nb_weight=0.7, nb_alpha=0.5, lr_learning_rate=0.1, lr_epochs=180, lr_reg_strength=0.01):
        self.nb_weight = nb_weight
        self.nb_alpha = nb_alpha
        self.lr_learning_rate = lr_learning_rate
        self.lr_epochs = lr_epochs
        self.lr_reg_strength = lr_reg_strength

    def fit(self, X, y):
        if not 0 <= self.nb_weight <= 1:
            raise ValueError("nb_weight phải nằm trong [0, 1].")
        self.naive_bayes_ = MultinomialNBManual(alpha=self.nb_alpha).fit(X, y)
        self.logistic_ = LogisticRegressionGD(
            learning_rate=self.lr_learning_rate,
            epochs=self.lr_epochs,
            reg_strength=self.lr_reg_strength,
        ).fit(X, y)
        self.classes_ = np.array([0, 1])
        self.loss_curve_ = list(self.logistic_.loss_curve_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        nb_probability = self.naive_bayes_.predict_proba(X)
        lr_probability = self.logistic_.predict_proba(X)
        return self.nb_weight * nb_probability + (1 - self.nb_weight) * lr_probability

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)

    def decision_function(self, X) -> np.ndarray:
        probability = np.clip(self.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
        return np.log(probability / (1 - probability))

    @property
    def feature_importance_(self):
        return (
            self.nb_weight * (self.naive_bayes_.feature_log_prob_[1] - self.naive_bayes_.feature_log_prob_[0])
            + (1 - self.nb_weight) * self.logistic_.coef_
        )
