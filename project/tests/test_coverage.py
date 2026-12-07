import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from coverage import DISTANCE_BANDS, TRACT_COVERAGE, haversine_km

COVERAGE_BY_STATE = ROOT / "report" / "tables" / "coverage_by_state.csv"


def test_haversine_known_distance():
    self_dist = haversine_km([39.048], [-94.571], [39.048], [-94.571])
    assert self_dist.shape == (1, 1)
    assert self_dist.dtype == np.float64
    assert np.isclose(self_dist[0, 0], 0.0, atol=1e-12)

    kc_stl = haversine_km([39.048], [-94.571], [38.656], [-90.199])
    assert kc_stl.shape == (1, 1)
    assert 370.0 <= kc_stl[0, 0] <= 410.0


def test_coverage_invariants():
    cov = pd.read_parquet(TRACT_COVERAGE)
    summary = pd.read_csv(COVERAGE_BY_STATE)

    assert cov["geoid"].is_unique
    assert int(cov.isna().sum().sum()) == 0
    assert (cov["nearest_km"] >= 0.0).all()
    assert list(cov["distance_band"].cat.categories) == DISTANCE_BANDS

    mo_pop = int(cov.loc[cov["state"] == "Missouri", "population"].sum())
    ks_pop = int(cov.loc[cov["state"] == "Kansas", "population"].sum())
    assert 6_000_000 <= mo_pop <= 6_300_000
    assert 2_800_000 <= ks_pop <= 3_100_000

    s2025 = summary[summary["year"] == 2025].set_index("state")
    assert int(s2025.loc["Combined", "active_monitors"]) == 22
    assert int(s2025.loc["Missouri", "population"]) == mo_pop
    assert int(s2025.loc["Kansas", "population"]) == ks_pop

    for _, row in summary.iterrows():
        assert row["pct_gt_10km"] >= row["pct_gt_20km"] >= row["pct_gt_50km"]
        assert 0.0 <= row["pct_gt_50km"] <= 100.0
        assert 0.0 <= row["pct_gt_10km"] <= 100.0


if __name__ == "__main__":
    test_haversine_known_distance()
    print("ok  haversine self-distance is 0.0 and KC-to-St. Louis is within 370-410 km")
    test_coverage_invariants()
    print("ok  tract coverage and state summary invariants hold")
