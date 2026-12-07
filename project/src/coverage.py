import struct
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DAILY = PROCESSED_DIR / "daily.parquet"
TRACT_COVERAGE = PROCESSED_DIR / "tract_coverage.parquet"
TABLES = ROOT / "report" / "tables"
FIGURES = ROOT / "report" / "figures"
STATE_SHP_ZIP = RAW_DIR / "cb_2023_us_state_20m.zip"
DPI = 150

EARTH_RADIUS_KM = 6371.0
STATE_NAMES = {"20": "Kansas", "29": "Missouri"}
DISTANCE_BANDS = ["<=10 km", "10-20 km", "20-50 km", ">50 km"]
BAND_COLORS = {
    "<=10 km": "#2b83ba",
    "10-20 km": "#abdda4",
    "20-50 km": "#fdae61",
    ">50 km": "#d7191c",
}
STATE_COLORS = {"Missouri": "#1f77b4", "Kansas": "#d95f02"}

CENSUS_URLS = {
    "CenPop2020_Mean_TR20.txt": "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR20.txt",
    "CenPop2020_Mean_TR29.txt": "https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR29.txt",
    "national_county2020.txt": "https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt",
}


def download_census_files() -> dict[str, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, url in CENSUS_URLS.items():
        target = RAW_DIR / name
        if not target.exists():
            partial = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, partial)
            partial.rename(target)
        paths[name] = target
    return paths


def load_tracts(paths: dict[str, Path]) -> pd.DataFrame:
    dtype = {"STATEFP": str, "COUNTYFP": str, "TRACTCE": str}
    frames = [
        pd.read_csv(paths[f"CenPop2020_Mean_TR{fp}.txt"], encoding="utf-8-sig", dtype=dtype)
        for fp in ("20", "29")
    ]
    tracts = pd.concat(frames, ignore_index=True)
    counties = pd.read_csv(
        paths["national_county2020.txt"],
        sep="|",
        dtype={"STATEFP": str, "COUNTYFP": str},
        usecols=["STATEFP", "COUNTYFP", "COUNTYNAME"],
    )
    counties = counties[counties["STATEFP"].isin(STATE_NAMES)]
    tracts = tracts.merge(counties, on=["STATEFP", "COUNTYFP"], how="left", validate="many_to_one")
    tracts = tracts.rename(
        columns={
            "STATEFP": "state_fips",
            "COUNTYFP": "county_fips",
            "TRACTCE": "tract_code",
            "COUNTYNAME": "county_name",
            "POPULATION": "population",
            "LATITUDE": "lat",
            "LONGITUDE": "lon",
        }
    )
    tracts["geoid"] = tracts["state_fips"] + tracts["county_fips"] + tracts["tract_code"]
    tracts["state"] = tracts["state_fips"].map(STATE_NAMES)
    tracts["population"] = tracts["population"].astype("int64")
    tracts["lat"] = tracts["lat"].astype("float64")
    tracts["lon"] = tracts["lon"].astype("float64")
    cols = ["geoid", "state_fips", "state", "county_fips", "county_name", "tract_code", "population", "lat", "lon"]
    return tracts[cols].sort_values("geoid").reset_index(drop=True)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    a_lat = np.radians(np.atleast_1d(np.asarray(lat1, dtype=np.float64)))[:, None]
    a_lon = np.radians(np.atleast_1d(np.asarray(lon1, dtype=np.float64)))[:, None]
    b_lat = np.radians(np.atleast_1d(np.asarray(lat2, dtype=np.float64)))[None, :]
    b_lon = np.radians(np.atleast_1d(np.asarray(lon2, dtype=np.float64)))[None, :]
    dlat = b_lat - a_lat
    dlon = b_lon - a_lon
    h = np.sin(dlat / 2.0) ** 2 + np.cos(a_lat) * np.cos(b_lat) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def active_monitors(daily: pd.DataFrame, year: int) -> pd.DataFrame:
    sub = daily[daily["date"].dt.year == year]
    monitors = (
        sub.groupby("site_id", as_index=False)
        .agg(
            site_name=("site_name", "first"),
            state=("state", "first"),
            cbsa=("cbsa", "first"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            days=("date", "nunique"),
        )
        .sort_values("site_id")
        .reset_index(drop=True)
    )
    return monitors


def compute_tract_coverage(tracts: pd.DataFrame, monitors: pd.DataFrame) -> pd.DataFrame:
    dist = haversine_km(tracts["lat"], tracts["lon"], monitors["lat"], monitors["lon"])
    nearest_idx = np.argmin(dist, axis=1)
    nearest_km = dist[np.arange(len(tracts)), nearest_idx]
    out = tracts.copy()
    out["nearest_site_id"] = monitors["site_id"].to_numpy()[nearest_idx]
    out["nearest_site_name"] = monitors["site_name"].to_numpy()[nearest_idx]
    out["nearest_km"] = nearest_km
    out["distance_band"] = pd.cut(
        nearest_km,
        bins=[-np.inf, 10.0, 20.0, 50.0, np.inf],
        labels=DISTANCE_BANDS,
        right=True,
        ordered=True,
    )
    return out


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, q * cum[-1])])


def summarize_by_state(cov: pd.DataFrame, monitors: pd.DataFrame, year: int) -> pd.DataFrame:
    rows = []
    for label in ("Kansas", "Missouri", "Combined"):
        sub = cov if label == "Combined" else cov[cov["state"] == label]
        n_mon = len(monitors) if label == "Combined" else int((monitors["state"] == label).sum())
        pop = sub["population"].to_numpy(dtype=np.float64)
        km = sub["nearest_km"].to_numpy(dtype=np.float64)
        total_pop = float(pop.sum())
        rows.append(
            {
                "year": year,
                "state": label,
                "tracts": int(len(sub)),
                "population": int(total_pop),
                "active_monitors": int(n_mon),
                "pop_weighted_median_km": weighted_quantile(km, pop, 0.5),
                "pop_weighted_mean_km": float(np.average(km, weights=pop)),
                "pct_gt_10km": 100.0 * float(pop[km > 10.0].sum()) / total_pop,
                "pct_gt_20km": 100.0 * float(pop[km > 20.0].sum()) / total_pop,
                "pct_gt_50km": 100.0 * float(pop[km > 50.0].sum()) / total_pop,
            }
        )
    return pd.DataFrame(rows)


def worst_counties(cov: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    rows = []
    for (state, county_name), g in cov.groupby(["state", "county_name"], sort=False):
        pop = g["population"].to_numpy(dtype=np.float64)
        km = g["nearest_km"].to_numpy(dtype=np.float64)
        total_pop = float(pop.sum())
        if total_pop <= 0:
            continue
        pop_gt_20 = float(pop[km > 20.0].sum())
        pop_gt_50 = float(pop[km > 50.0].sum())
        nearest_site = (
            g.groupby("nearest_site_name")["population"].sum().sort_values(ascending=False).index[0]
        )
        rows.append(
            {
                "state": state,
                "county_name": county_name,
                "population": int(total_pop),
                "pop_gt_20km": int(pop_gt_20),
                "pct_gt_20km": 100.0 * pop_gt_20 / total_pop,
                "pop_gt_50km": int(pop_gt_50),
                "pct_gt_50km": 100.0 * pop_gt_50 / total_pop,
                "pop_weighted_mean_km": float(np.average(km, weights=pop)),
                "nearest_site_name": nearest_site,
            }
        )
    df = pd.DataFrame(rows)
    return (
        df.sort_values(["pop_gt_50km", "pop_gt_20km", "population"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def load_state_rings(fips_codes: set[str]) -> list[np.ndarray]:
    if not STATE_SHP_ZIP.exists():
        return []
    with zipfile.ZipFile(STATE_SHP_ZIP) as zf:
        dbf = zf.read("cb_2023_us_state_20m.dbf")
        shp = zf.read("cb_2023_us_state_20m.shp")

    n_rec, header_len, rec_len = struct.unpack("<IHH", dbf[4:12])
    fields = []
    pos = 32
    while dbf[pos] != 0x0D:
        name = dbf[pos : pos + 11].split(b"\x00", 1)[0].decode("ascii")
        length = dbf[pos + 16]
        fields.append((name, length))
        pos += 32

    keep_indices = set()
    offset = header_len
    for i in range(n_rec):
        rec = dbf[offset + 1 : offset + rec_len]
        offset += rec_len
        cursor = 0
        for name, length in fields:
            val = rec[cursor : cursor + length].decode("ascii", errors="ignore").strip()
            cursor += length
            if name == "STATEFP" and val in fips_codes:
                keep_indices.add(i)

    rings = []
    pos = 100
    rec_idx = 0
    while pos < len(shp):
        _, content_words = struct.unpack(">II", shp[pos : pos + 8])
        pos += 8
        content_len = content_words * 2
        if rec_idx in keep_indices:
            shape_type = struct.unpack("<I", shp[pos : pos + 4])[0]
            if shape_type == 5:
                n_parts, n_pts = struct.unpack("<II", shp[pos + 36 : pos + 44])
                parts = list(struct.unpack(f"<{n_parts}I", shp[pos + 44 : pos + 44 + 4 * n_parts]))
                pts_start = pos + 44 + 4 * n_parts
                pts = np.frombuffer(shp[pts_start : pts_start + 16 * n_pts], dtype="<f8").reshape(n_pts, 2)
                for p0, p1 in zip(parts, parts[1:] + [n_pts]):
                    rings.append(pts[p0:p1])
        pos += content_len
        rec_idx += 1
    return rings


def plot_coverage_gaps(cov: pd.DataFrame, monitors: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    for ring in load_state_rings(set(STATE_NAMES)):
        ax.plot(ring[:, 0], ring[:, 1], color="#555555", lw=0.9, zorder=1)
    sizes = 8.0 + 30.0 * np.sqrt(cov["population"].clip(lower=0) / max(cov["population"].max(), 1))
    for band in DISTANCE_BANDS:
        sub = cov[cov["distance_band"] == band]
        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=sizes.loc[sub.index],
            c=BAND_COLORS[band],
            alpha=0.82,
            edgecolors="none",
            label=band,
            zorder=2,
        )
    ax.scatter(
        monitors["lon"],
        monitors["lat"],
        s=95,
        marker="*",
        c="#ffd92f",
        edgecolors="#111111",
        linewidths=0.9,
        label=f"Active 2025 monitors (n={len(monitors)})",
        zorder=4,
    )
    ax.set_aspect(1.0 / np.cos(np.radians(38.5)))
    ax.set_xlim(-102.4, -88.8)
    ax.set_ylim(35.5, 40.8)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("2020 Census tracts by distance to nearest active 2025 monitor")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    ax = axes[1]
    grid_km = np.linspace(0.0, 150.0, 301)
    thresholds = [10, 20, 50]
    for state in ("Missouri", "Kansas"):
        sub = cov[cov["state"] == state]
        km = sub["nearest_km"].to_numpy(dtype=np.float64)
        pop = sub["population"].to_numpy(dtype=np.float64)
        total_pop = pop.sum()
        cdf = np.array([100.0 * pop[km <= d].sum() / total_pop for d in grid_km])
        ax.plot(grid_km, cdf, lw=2.3, color=STATE_COLORS[state], label=state)
        for d in thresholds:
            share = 100.0 * pop[km <= d].sum() / total_pop
            ax.scatter([d], [share], s=34, color=STATE_COLORS[state], zorder=4)
            y_off = 2.8 if state == "Kansas" else -5.0
            x_off = -1.5 if (state == "Kansas" and d == 10) else 2.2
            ha = "right" if (state == "Kansas" and d == 10) else "left"
            ax.annotate(
                f"{share:.0f}%",
                xy=(d, share),
                xytext=(d + x_off, np.clip(share + y_off, 2.0, 96.0)),
                ha=ha,
                fontsize=8.5,
                fontweight="semibold",
                color=STATE_COLORS[state],
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
            )
    for d in thresholds:
        ax.axvline(d, color="#666666", linestyle="--", lw=1.0, alpha=0.7)
        ha = "right" if d == 10 else "left"
        dx = -1.2 if d == 10 else 1.4
        ax.text(d + dx, 97.5, f"{d} km", fontsize=8, color="#444444", ha=ha, va="top")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Distance to nearest active 2025 monitor (km)")
    ax.set_ylabel("Share of residents within distance d (%)")
    ax.set_title("Share of residents within distance d of an active 2025 monitor")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "11_coverage_gaps.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    paths = download_census_files()
    tracts = load_tracts(paths)
    daily = pd.read_parquet(DAILY)

    monitors_2022 = active_monitors(daily, 2022)
    monitors_2025 = active_monitors(daily, 2025)

    cov_2022 = compute_tract_coverage(tracts, monitors_2022)
    cov_2025 = compute_tract_coverage(tracts, monitors_2025)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    cov_2025.to_parquet(TRACT_COVERAGE, index=False)

    summary = pd.concat(
        [
            summarize_by_state(cov_2022, monitors_2022, 2022),
            summarize_by_state(cov_2025, monitors_2025, 2025),
        ],
        ignore_index=True,
    )
    summary.to_csv(TABLES / "coverage_by_state.csv", index=False)

    counties = worst_counties(cov_2025, top_n=15)
    counties.to_csv(TABLES / "coverage_worst_counties.csv", index=False)

    plot_coverage_gaps(cov_2025, monitors_2025)


if __name__ == "__main__":
    main()
