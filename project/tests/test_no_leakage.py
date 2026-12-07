import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import CLIM_COLUMNS, FEATURES, HORIZONS, TRAIN_END, build_features, evaluation_rows
from models import PARAMS, date_blocked_splits

DAILY = ROOT / "data" / "processed" / "daily.parquet"
KEYS = ["site_id", "issue_date", "horizon"]


def corrupt_after(daily: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = daily.copy()
    after = out["date"] > cutoff
    out.loc[after, "pm25"] = out.loc[after, "pm25"] * 100 + 1000
    return out


def features_of(daily: pd.DataFrame) -> pd.DataFrame:
    return build_features(daily).sort_values(KEYS).set_index(KEYS)


def test_features_ignore_values_after_issue_day():
    daily = pd.read_parquet(DAILY)
    cutoff = pd.Timestamp("2024-06-30")
    clean = features_of(daily)
    dirty = features_of(corrupt_after(daily, cutoff))
    issued = clean.index.get_level_values("issue_date") <= cutoff
    assert issued.sum() > 0
    pd.testing.assert_frame_equal(clean.loc[issued, FEATURES], dirty.loc[issued, FEATURES])

    later = ~issued
    assert not clean.loc[later, "lag0"].equals(dirty.loc[later, "lag0"]), "corruption must reach later rows"
    late_targets = issued & (clean["target_date"] > cutoff).to_numpy() & clean["y"].notna().to_numpy()
    assert (dirty.loc[late_targets, "y"] != clean.loc[late_targets, "y"]).all(), "y after cutoff must change"


def test_climatology_uses_training_years_only():
    daily = pd.read_parquet(DAILY)
    clean = features_of(daily)
    dirty = features_of(corrupt_after(daily, TRAIN_END))
    pd.testing.assert_frame_equal(clean[CLIM_COLUMNS], dirty[CLIM_COLUMNS])
    later = clean["target_date"] > TRAIN_END
    assert later.sum() > 0


def test_date_blocked_splits_have_no_day_overlap_or_horizon_gap():
    daily = pd.read_parquet(DAILY)
    rows = evaluation_rows(build_features(daily))
    n_splits = PARAMS["ridge"]["date_blocked_cv_folds"]
    for h in HORIZONS:
        train = rows[(rows["horizon"] == h) & (rows["split"] == "train")].sort_values(
            ["issue_date", "site_id"]
        ).reset_index(drop=True)
        splits = date_blocked_splits(train, h, n_splits)
        assert len(splits) == n_splits
        for tr_idx, va_idx in splits:
            assert len(tr_idx) > 0 and len(va_idx) > 0
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            assert set(tr["issue_date"]).isdisjoint(set(va["issue_date"]))
            assert tr["target_date"].max() < va["issue_date"].min()


if __name__ == "__main__":
    test_features_ignore_values_after_issue_day()
    print("ok  features for issue_date <= cutoff are unchanged when later pm25 is corrupted")
    test_climatology_uses_training_years_only()
    print("ok  climatology is unchanged when 2024-2025 pm25 is corrupted")
    test_date_blocked_splits_have_no_day_overlap_or_horizon_gap()
    print("ok  date-blocked CV folds have disjoint issue days and target_date < validation issue_date")
