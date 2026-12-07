import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARAMS = {
    "ridge": {"log10_alpha_grid": (-2, 4, 25), "date_blocked_cv_folds": 5},
    "random_forest": {
        "n_estimators": 300, "max_depth": 10, "min_samples_leaf": 40, "max_features": 0.5,
        "n_jobs": -1, "random_state": 42,
    },
    "gbdt": {
        "loss": "absolute_error", "learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 15,
        "min_samples_leaf": 50, "l2_regularization": 5.0,
        # Its internal validation split is random, which would mix future and past days.
        "early_stopping": False,
        "random_state": 42,
    },
}
INTERVAL_ALPHAS = {80: 0.20, 95: 0.05}


class ColumnForecast:
    """A baseline that forecasts one feature column unchanged."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ColumnForecast":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.column].to_numpy()


def date_blocked_splits(
    train: pd.DataFrame, horizon: int, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding folds over issue_date with a horizon gap so training targets precede validation issues."""
    dates = np.sort(train["issue_date"].unique())
    fold_size = len(dates) // (n_splits + 1)
    issue = train["issue_date"].to_numpy()
    target = train["target_date"].to_numpy()
    splits = []
    for k in range(1, n_splits + 1):
        tr_end = dates[k * fold_size - 1]
        va_start = tr_end + pd.Timedelta(days=horizon + 1)
        va_end = dates[min((k + 1) * fold_size - 1, len(dates) - 1)]
        tr_idx = np.flatnonzero(target <= tr_end)
        va_idx = np.flatnonzero((issue >= va_start) & (issue <= va_end))
        splits.append((tr_idx, va_idx))
    return splits


def ridge(cv):
    p = PARAMS["ridge"]
    return make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(*p["log10_alpha_grid"]), cv=cv),
    )


MODELS = {
    "persistence": lambda cv: ColumnForecast("lag0"),
    "seasonal": lambda cv: ColumnForecast("clim_target"),
    "ridge": ridge,
    "random_forest": lambda cv: RandomForestRegressor(**PARAMS["random_forest"]),
    "gbdt": lambda cv: HistGradientBoostingRegressor(**PARAMS["gbdt"]),
}


def conformal_halfwidth(abs_residuals: np.ndarray, alpha: float) -> float:
    """Split-conformal half-width: the ceil((n+1)(1-alpha))-th smallest calibration residual."""
    n = len(abs_residuals)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(abs_residuals)[k - 1])


def params_table() -> pd.DataFrame:
    return pd.DataFrame(
        [(model, name, str(value)) for model, p in PARAMS.items() for name, value in p.items()],
        columns=["model", "param", "value"],
    )
