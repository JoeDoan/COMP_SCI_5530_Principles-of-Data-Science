import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import evaluate
from features import FEATURES, HORIZONS, build_features, evaluation_rows, row_counts
from models import (
    ColumnForecast,
    INTERVAL_ALPHAS,
    MODELS,
    PARAMS,
    conformal_halfwidth,
    date_blocked_splits,
    params_table,
)

ID_COLUMNS = ["site_id", "state", "cbsa", "issue_date", "target_date", "horizon", "split"]
FORECAST_COLUMNS = [*ID_COLUMNS, "model", "yhat", "lo80", "hi80", "lo95", "hi95", "y"]


def forecast_one(model, train: pd.DataFrame, scored: pd.DataFrame, name: str) -> pd.DataFrame:
    model.fit(train[FEATURES], train["y"])
    yhat = model.predict(scored[FEATURES])
    if not isinstance(model, ColumnForecast):
        yhat = np.maximum(yhat, 0.0)
    out = scored[[*ID_COLUMNS, "y"]].assign(model=name, yhat=yhat)
    cal = out[out["split"] == "cal"]
    abs_residuals = (cal["y"] - cal["yhat"]).abs().to_numpy()
    for level, alpha in INTERVAL_ALPHAS.items():
        q = conformal_halfwidth(abs_residuals, alpha)
        out[f"lo{level}"] = np.maximum(out["yhat"] - q, 0.0)
        out[f"hi{level}"] = out["yhat"] + q
    return out[FORECAST_COLUMNS]


def feature_importance(ridge, gbdt, cal: pd.DataFrame) -> pd.DataFrame:
    perm = permutation_importance(gbdt, cal[FEATURES], cal["y"], scoring="neg_mean_absolute_error",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    return pd.DataFrame({
        "feature": FEATURES,
        "ridge_coef": ridge[-1].coef_,
        "gbdt_perm_mae": perm.importances_mean,
        "gbdt_perm_mae_std": perm.importances_std,
    })


def main() -> None:
    start = time.perf_counter()
    daily = pd.read_parquet(evaluate.DAILY)
    evaluate.TABLES.mkdir(parents=True, exist_ok=True)

    threshold = evaluate.high_threshold(daily)
    print(f"high-pollution threshold (2024 90th percentile): {threshold:.2f} µg/m³")
    pd.DataFrame({"threshold": [threshold], "definition": ["90th percentile of daily pm25, all sites, 2024"]}).to_csv(
        evaluate.TABLES / "threshold.csv", index=False)

    feats = build_features(daily)
    rows = evaluation_rows(feats)
    counts = row_counts(feats, rows)
    counts.to_csv(evaluate.TABLES / "row_counts.csv", index=False)
    print(counts.to_string(index=False))

    forecasts, alphas = [], []
    for h in HORIZONS:
        data = rows[rows["horizon"] == h]
        train = data[data["split"] == "train"].sort_values(["issue_date", "site_id"]).reset_index(drop=True)
        splits = date_blocked_splits(train, h, PARAMS["ridge"]["date_blocked_cv_folds"])
        scored = data[data["split"] != "train"]
        fitted = {}
        for name, factory in MODELS.items():
            t = time.perf_counter()
            fitted[name] = factory(splits)
            forecasts.append(forecast_one(fitted[name], train, scored, name))
            print(f"h={h} {name:<14} {time.perf_counter() - t:6.1f}s")
        alphas.append({"horizon": h, "alpha": fitted["ridge"][-1].alpha_})
        if h == 1:
            importance = feature_importance(fitted["ridge"], fitted["gbdt"], scored[scored["split"] == "cal"])
            importance.to_csv(evaluate.TABLES / "feature_importance_h1.csv", index=False)

    fc = pd.concat(forecasts, ignore_index=True)
    fc.to_parquet(evaluate.FORECASTS, index=False)
    pd.DataFrame(alphas).to_csv(evaluate.TABLES / "ridge_alphas.csv", index=False)
    params_table().to_csv(evaluate.TABLES / "model_params.csv", index=False)

    tables = evaluate.run(fc, threshold, daily.drop_duplicates("site_id")[["site_id", "site_name"]])
    overall = tables["metrics_overall"]
    print(overall[overall["horizon"] == 1].to_string(index=False, float_format="%.3f"))
    print(f"{len(fc)} forecast rows -> {evaluate.FORECASTS}")
    print(f"runtime {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
