import math

import numpy as np
import pandas as pd

HORIZONS = (1, 2, 3, 5, 7)
TRAIN_END = pd.Timestamp("2023-12-31")
SPLIT_BY_YEAR = {2024: "cal", 2025: "test"}
CLIM_WINDOW = 31
MIN_SITE_CLIM_DAYS = 365
LAGS = (0, 1, 2, 3, 6)
CLIM_COLUMNS = ["clim_target"]
FEATURES = [
    *(f"lag{k}" for k in LAGS),
    "roll7_mean", "roll7_max", "roll30_mean", "net_mean_t",
    *CLIM_COLUMNS, "doy_sin", "doy_cos",
]


def day_of_year(dates: pd.Series) -> np.ndarray:
    return np.minimum(dates.dt.dayofyear.to_numpy(), 365)


def smoothed_doy_mean(obs: pd.DataFrame) -> np.ndarray:
    doy = day_of_year(obs["date"]) - 1
    sums = np.bincount(doy, weights=obs["pm25"], minlength=365)
    counts = np.bincount(doy, minlength=365).astype(float)
    half = CLIM_WINDOW // 2
    kernel = np.ones(CLIM_WINDOW)

    def circular_window_sum(a: np.ndarray) -> np.ndarray:
        return np.convolve(np.concatenate([a[-half:], a, a[:half]]), kernel, mode="valid")

    return circular_window_sum(sums) / circular_window_sum(counts)


def climatology(daily: pd.DataFrame) -> pd.DataFrame:
    """Smoothed mean pm25 by day of year (rows 1..365), one column per site, from training dates only."""
    train = daily[daily["date"] <= TRAIN_END]
    coords = {
        row.site_id: (float(row.lat), float(row.lon))
        for row in daily.drop_duplicates("site_id")[["site_id", "lat", "lon"]].itertuples(index=False)
    }
    eligible = {
        site: smoothed_doy_mean(obs)
        for site, obs in train.groupby("site_id")
        if len(obs) >= MIN_SITE_CLIM_DAYS
    }

    def nearest_curve(site: str) -> np.ndarray:
        lat1, lon1 = coords[site]
        cos_lat = math.cos(math.radians(lat1))
        nearest = min(
            eligible,
            key=lambda other: math.hypot(lat1 - coords[other][0], (lon1 - coords[other][1]) * cos_lat),
        )
        return eligible[nearest]

    curves = {site: eligible[site] if site in eligible else nearest_curve(site) for site in coords}
    return pd.DataFrame(curves, index=pd.RangeIndex(1, 366, name="doy"))


def split_of(target_date: pd.Series) -> pd.Series:
    split = target_date.dt.year.map(SPLIT_BY_YEAR)
    return split.mask(target_date <= TRAIN_END, "train")


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per (site_id, issue_date, horizon) on each site's daily calendar; missing days stay NaN."""
    clim = climatology(daily)
    net_mean = daily.groupby("date")["pm25"].mean()
    frames = []
    for site, obs in daily.groupby("site_id"):
        pm = obs.set_index("date")["pm25"].asfreq("D")
        base = pd.DataFrame({f"lag{k}": pm.shift(k) for k in LAGS})
        base["roll7_mean"] = pm.rolling(7, min_periods=4).mean()
        base["roll7_max"] = pm.rolling(7, min_periods=4).max()
        base["roll30_mean"] = pm.rolling(30, min_periods=15).mean()
        base["net_mean_t"] = net_mean.reindex(pm.index).to_numpy()
        base = base.rename_axis("issue_date").reset_index()
        for h in HORIZONS:
            f = base.assign(site_id=site, horizon=h, y=pm.shift(-h).to_numpy())
            f["target_date"] = f["issue_date"] + pd.Timedelta(days=h)
            f["clim_target"] = clim[site].to_numpy()[day_of_year(f["target_date"]) - 1]
            frames.append(f)
    feats = pd.concat(frames, ignore_index=True)

    angle = 2 * np.pi * day_of_year(feats["target_date"]) / 365
    feats["doy_sin"] = np.sin(angle)
    feats["doy_cos"] = np.cos(angle)
    feats["split"] = split_of(feats["target_date"])

    sites = daily.drop_duplicates("site_id").set_index("site_id")[["state", "cbsa"]]
    feats = feats.join(sites, on="site_id")
    ids = ["site_id", "state", "cbsa", "issue_date", "target_date", "horizon", "split"]
    return feats[ids + FEATURES + ["y"]]


def evaluation_rows(feats: pd.DataFrame) -> pd.DataFrame:
    """The common evaluation set: every model is fit and scored on exactly these rows."""
    return feats.dropna(subset=[*FEATURES, "y", "split"]).reset_index(drop=True)


def row_counts(feats: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    with_y = feats.dropna(subset=["y", "split"]).groupby(["split", "horizon"]).size().rename("rows_with_y")
    usable = rows.groupby(["split", "horizon"]).size().rename("rows_evaluated")
    counts = pd.concat([with_y, usable], axis=1).reset_index()
    counts["dropped_for_missing_features"] = counts["rows_with_y"] - counts["rows_evaluated"]
    order = {"train": 0, "cal": 1, "test": 2}
    return counts.sort_values(["split", "horizon"], key=lambda c: c.map(order) if c.name == "split" else c)
