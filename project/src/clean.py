from pathlib import Path

import pandas as pd

from download import PARAMETER, RAW_DIR, YEARS

STATES = {"Missouri", "Kansas"}
PROCESSED_DIR = RAW_DIR.parent / "processed"
MIN_OBS_PCT = 75
DAILY_DURATIONS = {"24 HOUR", "24-HR BLK AVG"}
T640_CORRECTED = "Corrected|Network Data Alignment"
NON_METRO = "Non-metro"


def load_raw() -> pd.DataFrame:
    frames = [pd.read_csv(RAW_DIR / f"daily_{PARAMETER}_{y}.zip", low_memory=False) for y in YEARS]
    return pd.concat(frames, ignore_index=True)


def is_uncorrected_t640(method: pd.Series) -> pd.Series:
    return method.str.contains("T640", regex=False) & ~method.str.contains(T640_CORRECTED)


def to_daily(raw: pd.DataFrame) -> pd.DataFrame:
    rows = raw[
        raw["State Name"].isin(STATES)
        # "1 HOUR" rows repeat the same instrument-day as the 24-hour rows.
        & raw["Sample Duration"].isin(DAILY_DURATIONS)
        # Raw T640/T640X output reads high; every uncorrected site-day also has a corrected stream.
        & ~is_uncorrected_t640(raw["Method Name"])
        # On flagged event days EPA adds a second row with the event hours removed; keep what was measured.
        & (raw["Event Type"] != "Excluded")
        & (raw["Observation Percent"] >= MIN_OBS_PCT)
    ].copy()
    rows["site_id"] = (
        rows["State Code"].astype(str).str.zfill(2)
        + "-" + rows["County Code"].astype(str).str.zfill(3)
        + "-" + rows["Site Num"].astype(str).str.zfill(4)
    )
    rows["date"] = pd.to_datetime(rows["Date Local"])

    daily = rows.groupby(["site_id", "date"], as_index=False).agg(
        pm25=("Arithmetic Mean", "mean"),
        n_instruments=("POC", "nunique"),
        obs_pct=("Observation Percent", "max"),
    )
    rows["site_name"] = rows["Local Site Name"].fillna(rows["Address"])
    rows["cbsa"] = rows["CBSA Name"].fillna(NON_METRO)
    sites = rows.groupby("site_id", as_index=False).agg(
        site_name=("site_name", "first"),
        lat=("Latitude", "first"),
        lon=("Longitude", "first"),
        county=("County Name", "first"),
        state=("State Name", "first"),
        cbsa=("cbsa", "first"),
    )
    daily = daily.merge(sites, on="site_id", validate="many_to_one")
    assert not daily.duplicated(["site_id", "date"]).any(), "(site_id, date) must be unique"
    assert not daily.isna().any().any(), "daily table must not contain nulls"
    return daily.sort_values(["site_id", "date"], ignore_index=True)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily = to_daily(load_raw())
    out: Path = PROCESSED_DIR / "daily.parquet"
    daily.to_parquet(out, index=False)

    summary = daily.groupby(["state", "cbsa", "site_id", "site_name"]).agg(
        first=("date", "min"), last=("date", "max"), days=("date", "size"),
        mean_pm25=("pm25", "mean"), max_pm25=("pm25", "max"),
    )
    summary["years"] = (summary["days"] / 365.25).round(1)
    print(f"{len(daily)} rows -> {out}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
