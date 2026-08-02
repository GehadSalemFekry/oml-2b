import numpy as np
from scipy.optimize import minimize
from torchvision import datasets, transforms


class ManualLogisticRegression:
    """Binary logistic regression trained from scratch with NumPy.

    Replicates the default settings of
    ``sklearn.linear_model.LogisticRegression(max_iter=1000)``:

    * ``penalty="l2"`` with ``C=1.0``,
    * ``fit_intercept=True``,
    * ``tol=1e-4``,
    * ``solver="lbfgs"`` (scipy's L-BFGS-B with ``maxls=50`` and
      ``ftol=64 * eps``, as used by sklearn).

    The objective matches sklearn exactly:

        mean_i(-y_i log p_i - (1 - y_i) log(1 - p_i)) + (1 / (2 * C * n)) * ||w||^2

    with the intercept left unregularized. Because the same objective,
    initialization and optimizer options are used, the fitted coefficients
    reproduce sklearn's to machine precision.
    """

    def __init__(
        self,
        penalty: str = "l2",
        C: float = 1.0,
        tol: float = 1e-4,
        max_iter: int = 1000,
        fit_intercept: bool = True,
    ):
        if penalty != "l2":
            raise ValueError(
                f"ManualLogisticRegression only supports penalty='l2', got {penalty!r}."
            )
        self.penalty = penalty
        self.C = C
        self.tol = tol
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept

    @staticmethod
    def _sigmoid(values):
        """Compute the sigmoid without overflowing for large logits."""
        values = np.asarray(values, dtype=np.float64)
        probabilities = np.empty_like(values)
        positive = values >= 0
        probabilities[positive] = 1.0 / (1.0 + np.exp(-values[positive]))  # For z >= 0
        exp_values = np.exp(values[~positive])
        probabilities[~positive] = exp_values / (1.0 + exp_values)  # For z < 0
        return probabilities

    def _loss_and_grad(self, w, X, y, l2_reg_strength):
        n_samples, n_features = X.shape
        weights = w[:n_features]
        intercept = w[n_features] if self.fit_intercept else 0.0

        logits = X @ weights + intercept
        probabilities = self._sigmoid(logits)
        errors = probabilities - y

        grad = np.empty_like(w)
        grad[:n_features] = (X.T @ errors) / n_samples + l2_reg_strength * weights
        if self.fit_intercept:
            grad[n_features] = errors.mean()

        # logaddexp gives a stable binary cross-entropy calculation.
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits)
        loss += 0.5 * l2_reg_strength * np.dot(weights, weights)
        return loss, grad

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).reshape(-1)

        self.classes_ = np.unique(y)
        if self.classes_.shape[0] != 2:
            raise ValueError(
                "ManualLogisticRegression is a binary classifier, got "
                f"{self.classes_.shape[0]} classes."
            )

        n_samples, n_features = X.shape
        y_bin = (y == self.classes_[1]).astype(np.float64)

        l2_reg_strength = 1.0 / (self.C * n_samples)
        w0 = np.zeros(n_features + int(self.fit_intercept), dtype=np.float64)

        self.loss_history_ = []

        def callback(xk, *_):
            loss, _ = self._loss_and_grad(
                np.asarray(xk, dtype=np.float64), X, y_bin, l2_reg_strength
            )
            self.loss_history_.append(float(loss))

        opt_res = minimize(
            self._loss_and_grad,
            w0,
            method="L-BFGS-B",
            jac=True,
            args=(X, y_bin, l2_reg_strength),
            callback=callback,
            options={
                "maxiter": self.max_iter,
                "maxls": 50,
                "gtol": self.tol,
                "ftol": 64 * np.finfo(float).eps,
            },
        )

        w = opt_res.x
        self.weights_ = w[:n_features]
        self.bias_ = float(w[n_features]) if self.fit_intercept else 0.0
        self.n_iter_ = int(opt_res.nit)

        if opt_res.status != 0:
            import warnings

            warnings.warn(
                "ManualLogisticRegression did not converge within "
                f"max_iter={self.max_iter} iterations. Consider increasing max_iter."
            )

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        logits = X @ self.weights_ + self.bias_
        return (logits >= 0.0).astype(np.int64)

    def score(self, X, y):
        y = np.asarray(y).reshape(-1)
        return float(np.mean(self.predict(X) == y))
