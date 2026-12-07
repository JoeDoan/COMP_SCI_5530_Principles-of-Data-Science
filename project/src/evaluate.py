from pathlib import Path
from textwrap import shorten

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models import MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DAILY = ROOT / "data" / "processed" / "daily.parquet"
FORECASTS = ROOT / "data" / "processed" / "forecasts.parquet"
TABLES = ROOT / "report" / "tables"
FIGURES = ROOT / "report" / "figures"
DPI = 150

SEASONS = ["DJF", "MAM", "JJA", "SON"]
SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
MODEL_ORDER = list(MODELS)
COLORS = {"persistence": "#7f7f7f", "seasonal": "#bcbd22", "ridge": "#1f77b4",
          "random_forest": "#2ca02c", "gbdt": "#d62728"}
FOCUS = ["persistence", "ridge", "gbdt"]
TIMELINE_SITE = "29-095-0034"
METRIC_COLUMNS = ["n", "MAE", "RMSE", "bias", "skill_vs_persistence", "high_day_n", "high_day_MAE",
                  "POD", "FAR", "cov80", "cov95", "width80", "width95"]


def high_threshold(daily: pd.DataFrame) -> float:
    return float(daily.loc[daily["date"].dt.year == 2024, "pm25"].quantile(0.90))


def score(g: pd.DataFrame, threshold: float) -> pd.Series:
    err = g["yhat"] - g["y"]
    high = g["y"] >= threshold
    warned = g["yhat"] >= threshold
    return pd.Series({
        "n": len(g),
        "MAE": err.abs().mean(),
        "RMSE": np.sqrt((err**2).mean()),
        "bias": err.mean(),
        "high_day_n": int(high.sum()),
        "high_day_MAE": err[high].abs().mean(),
        "POD": warned[high].mean(),
        "FAR": (~high[warned]).mean(),
        "cov80": g["y"].between(g["lo80"], g["hi80"]).mean(),
        "cov95": g["y"].between(g["lo95"], g["hi95"]).mean(),
        "width80": (g["hi80"] - g["lo80"]).mean(),
        "width95": (g["hi95"] - g["lo95"]).mean(),
    })


def metrics(fc: pd.DataFrame, keys: list[str], threshold: float) -> pd.DataFrame:
    cols = ["y", "yhat", "lo80", "hi80", "lo95", "hi95"]
    m = fc.groupby([*keys, "model"], observed=True)[cols].apply(score, threshold).reset_index()
    base = m.loc[m["model"] == "persistence", [*keys, "MAE"]].rename(columns={"MAE": "MAE_persistence"})
    m = m.merge(base, on=keys)
    m["skill_vs_persistence"] = 1 - m["MAE"] / m["MAE_persistence"]
    m["model"] = pd.Categorical(m["model"], MODEL_ORDER, ordered=True)
    m["n"] = m["n"].astype(int)
    m["high_day_n"] = m["high_day_n"].astype(int)
    return m.sort_values([*keys, "model"])[[*keys, "model", *METRIC_COLUMNS]].reset_index(drop=True)


def with_season(fc: pd.DataFrame) -> pd.DataFrame:
    season = pd.Categorical(fc["target_date"].dt.month.map(SEASON_OF_MONTH), SEASONS, ordered=True)
    return fc.assign(season=season)


def build_tables(fc: pd.DataFrame, threshold: float, sites: pd.DataFrame) -> dict[str, pd.DataFrame]:
    test_h1 = with_season(fc[(fc["split"] == "test") & (fc["horizon"] == 1)])
    overall = metrics(fc, ["split", "horizon"], threshold)
    overall = overall[["split", "model", "horizon", *METRIC_COLUMNS]]
    overall = overall.sort_values(["split", "model", "horizon"], key=lambda c: c.map({"cal": 0, "test": 1}) if c.name == "split" else c)
    by_site = metrics(test_h1, ["site_id", "state", "cbsa"], threshold)
    by_site.insert(1, "site_name", by_site["site_id"].map(sites.set_index("site_id")["site_name"]))
    return {
        "metrics_overall": overall.reset_index(drop=True),
        "metrics_by_season_h1": metrics(test_h1, ["season"], threshold),
        "metrics_by_site_h1": by_site,
        "metrics_by_state_h1": metrics(test_h1, ["state"], threshold),
    }


def best_model(overall: pd.DataFrame) -> str:
    """Lowest calibration-year MAE at h=1, so the choice never looks at test data."""
    cal = overall[(overall["split"] == "cal") & (overall["horizon"] == 1)]
    return str(cal.loc[cal["MAE"].idxmin(), "model"])


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_horizon_decay(overall: pd.DataFrame) -> None:
    test = overall[overall["split"] == "test"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in MODEL_ORDER:
        m = test[test["model"] == model]
        ax.plot(m["horizon"], m["MAE"], marker="o", lw=2, color=COLORS[model], label=model)
    ax.set_xticks(sorted(test["horizon"].unique()))
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel("Test MAE (µg/m³)")
    ax.set_title("Test-year (2025) error grows with lead time")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(fig, "05_horizon_decay.png")


def plot_model_comparison(overall: pd.DataFrame, threshold: float) -> None:
    h1 = overall[(overall["split"] == "test") & (overall["horizon"] == 1)].set_index("model").loc[MODEL_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    panels = [("MAE", "All days"), ("high_day_MAE", f"High-pollution days (observed ≥ {threshold:.1f} µg/m³)")]
    for ax, (col, title) in zip(axes, panels):
        bars = ax.bar(MODEL_ORDER, h1[col], color=[COLORS[m] for m in MODEL_ORDER])
        ax.bar_label(bars, fmt="%.2f", padding=2)
        ax.set_title(title)
        ax.set_ylabel("Test MAE at h=1 (µg/m³)")
        ax.set_ylim(0, h1[col].max() * 1.15)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Next-day forecast error by model, test year 2025")
    fig.tight_layout()
    save(fig, "06_model_comparison_h1.png")


def coverage_bars(ax: plt.Axes, table: pd.DataFrame, labels: list[str]) -> None:
    x = np.arange(len(labels))
    for offset, level, color in [(-0.2, 80, "#9ecae1"), (0.2, 95, "#3182bd")]:
        bars = ax.bar(x + offset, table[f"cov{level}"] * 100, width=0.38, color=color, label=f"{level}% interval")
        ax.bar_label(bars, fmt="%.1f", label_type="center", fontsize=9)
        ax.hlines([level] * len(x), x + offset - 0.19, x + offset + 0.19, color="black", lw=2.5,
                  label="nominal coverage" if level == 95 else None)
    ax.set_xticks(x, labels)
    ax.set_ylim(50, 100)


def plot_interval_reliability(overall: pd.DataFrame, by_season: pd.DataFrame, best: str) -> None:
    h1 = overall[(overall["split"] == "test") & (overall["horizon"] == 1)].set_index("model").loc[MODEL_ORDER]
    season = by_season[by_season["model"] == best].set_index("season").loc[SEASONS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.4, 1]})
    coverage_bars(axes[0], h1, MODEL_ORDER)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Empirical coverage on test (%)")
    axes[0].set_title("Coverage by model, h=1")
    coverage_bars(axes[1], season, SEASONS)
    axes[1].set_title(f"Coverage by season for {best} (lowest 2024 MAE), h=1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Conformal interval reliability, test year 2025 (black tick = target coverage)")
    fig.tight_layout()
    save(fig, "07_interval_reliability.png")


def plot_error_by_season_site(by_season: pd.DataFrame, by_site: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1, 1.5]})

    ax = axes[0]
    x = np.arange(len(SEASONS))
    width = 0.8 / len(FOCUS)
    for i, model in enumerate(FOCUS):
        s = by_season[by_season["model"] == model].set_index("season").loc[SEASONS]
        ax.bar(x + (i - 1) * width, s["MAE"], width=width, color=COLORS[model], label=model)
    ax.set_xticks(x, SEASONS)
    ax.set_ylabel("Test MAE at h=1 (µg/m³)")
    ax.set_title("By season of the target day")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)

    ax = axes[1]
    wide = by_site[by_site["model"].isin(FOCUS)].pivot_table(
        index=["site_id", "site_name", "state"], columns="model", values="MAE", observed=True)
    wide = wide.sort_values("gbdt")
    labels = [f"{shorten(name, 26, placeholder='…')} ({'MO' if state == 'Missouri' else 'KS'})"
              for _, name, state in wide.index]
    y = np.arange(len(wide))
    height = 0.8 / len(FOCUS)
    for i, model in enumerate(FOCUS):
        ax.barh(y + (i - 1) * height, wide[model], height=height, color=COLORS[model], label=model)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Test MAE at h=1 (µg/m³)")
    ax.set_title("By monitor (sorted by gbdt MAE)")
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Where and when next-day forecasts miss, test year 2025")
    fig.tight_layout()
    save(fig, "08_error_by_season_site.png")


def plot_timeline(fc: pd.DataFrame, site_name: str) -> None:
    site = fc[(fc["site_id"] == TIMELINE_SITE) & (fc["horizon"] == 1) & (fc["split"] == "test")]
    ridge = site[site["model"] == "ridge"].set_index("target_date").sort_index()
    gbdt = site[site["model"] == "gbdt"].set_index("target_date").sort_index()
    # Reindex to every day so gaps in the record show as breaks rather than straight joins.
    days = pd.date_range(ridge.index.min(), ridge.index.max())
    ridge, gbdt = ridge.reindex(days), gbdt.reindex(days)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.fill_between(days, ridge["lo95"], ridge["hi95"], color="#1f77b4", alpha=0.12, label="ridge 95% interval")
    ax.fill_between(days, ridge["lo80"], ridge["hi80"], color="#1f77b4", alpha=0.25, label="ridge 80% interval")
    ax.plot(days, ridge["y"], color="black", lw=1.2, label="observed")
    ax.plot(days, ridge["yhat"], color=COLORS["ridge"], lw=1.1, label="ridge forecast")
    ax.plot(days, gbdt["yhat"], color=COLORS["gbdt"], lw=1.1, label="gbdt forecast")
    ax.set_ylabel("Daily PM2.5 (µg/m³)")
    ax.set_title(f"Next-day forecasts at {site_name} ({TIMELINE_SITE}), 2025 test year")
    ax.margins(x=0.01)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "09_timeline_example.png")


def plot_feature_importance(importance: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))

    ax = axes[0]
    r = importance.reindex(importance["ridge_coef"].abs().sort_values().index)
    ax.barh(r["feature"], r["ridge_coef"], color=np.where(r["ridge_coef"] >= 0, "#1f77b4", "#ff7f0e"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient per 1 SD of feature (µg/m³)")
    ax.set_title("Ridge standardized coefficients, h=1")
    ax.tick_params(axis="y", labelsize=9)

    ax = axes[1]
    g = importance.sort_values("gbdt_perm_mae")
    ax.barh(g["feature"], g["gbdt_perm_mae"], xerr=g["gbdt_perm_mae_std"], color=COLORS["gbdt"])
    ax.set_xlabel("Increase in MAE when shuffled (µg/m³)")
    ax.set_title("gbdt permutation importance on 2024 calibration, h=1")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    save(fig, "10_feature_importance.png")


def run(fc: pd.DataFrame, threshold: float, sites: pd.DataFrame) -> dict[str, pd.DataFrame]:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    tables = build_tables(fc, threshold, sites)
    for name, table in tables.items():
        table.to_csv(TABLES / f"{name}.csv", index=False)

    overall = tables["metrics_overall"]
    plot_horizon_decay(overall)
    plot_model_comparison(overall, threshold)
    plot_interval_reliability(overall, tables["metrics_by_season_h1"], best_model(overall))
    plot_error_by_season_site(tables["metrics_by_season_h1"], tables["metrics_by_site_h1"])
    plot_timeline(fc, sites.set_index("site_id").loc[TIMELINE_SITE, "site_name"])
    plot_feature_importance(pd.read_csv(TABLES / "feature_importance_h1.csv"))
    return tables


def main() -> None:
    daily = pd.read_parquet(DAILY)
    threshold = float(pd.read_csv(TABLES / "threshold.csv")["threshold"].iloc[0])
    run(pd.read_parquet(FORECASTS), threshold, daily.drop_duplicates("site_id")[["site_id", "site_name"]])


if __name__ == "__main__":
    main()
