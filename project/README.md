# Forecasting Air Quality and Monitor Coverage in Missouri and Kansas

**Authors:** Joe Doan & Kai Son · COMP-SCI 5530 Principles of Data Science (UMKC), Project 14.

## Final Submission Deliverables

- **Demo Video (Panopto):** https://umsystem.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=cb7d38a9-b571-4762-bae9-b51d0118bd40 (also recorded in [`video_link.txt`](video_link.txt))
- **Project Poster (1-Page PDF):** [`report/project_poster.pdf`](report/project_poster.pdf)
- **Final Report (PDF / LaTeX):** [`report/final_report.pdf`](report/final_report.pdf) / [`report/final_report.tex`](report/final_report.tex)
- **Offline Interactive Dashboard:** [`report/air_quality_dashboard.html`](report/air_quality_dashboard.html) (open directly in any browser, zero server or internet required)
- **Standalone Presentation Notebook:** [`notebooks/presentation.ipynb`](notebooks/presentation.ipynb)

This project answers two questions for daily fine particulate matter (PM2.5, EPA parameter `88101`) across Missouri and Kansas from 2018 through 2025. First, how accurately can time-ordered models forecast next-day and multi-day PM2.5 at each regulatory monitor without weather inputs? Second, where do residents live far from any active regulatory monitor?

## Headline Results

- **Cleaned monitoring record.** Eight years of EPA AirData daily files reduce from `169,394` raw Missouri and Kansas rows to `55,123` unique monitor-days across `25` monitors (`22` active in 2025: `13` in Missouri, `9` in Kansas).
- **2025 held-out forecasting (`h = 1`, `n = 7,465` forecasts).** Model selection locked on the 2024 calibration year picks L1-loss Histogram Gradient Boosted Trees (`GBDT`, 2024 MAE `2.244` µg/m³). On the held-out 2025 test year, `GBDT` reaches `2.455` µg/m³ MAE (`+14.3%` skill vs persistence MAE `2.866` µg/m³, RMSE `4.256` µg/m³). Random Forest reaches `2.504` µg/m³ (`+12.6%`) and Ridge reaches `2.521` µg/m³ (`+12.0%`). All learned models converge toward seasonal climatology by `h = 3` days ahead and miss sudden unannounced smoke spikes.
- **Uncertainty intervals.** Split conformal prediction calibrated on 2024 achieves `78.7%` empirical coverage at the nominal `80%` level and `94.0%` at the nominal `95%` level for `GBDT` (`h = 1`) on 2025.
- **Monitor coverage gaps (Phase 5A, 2025 network).** Across `2,483` 2020 Census tracts (`9,092,793` residents), `72.1%` (`6,555,402`) live more than `10` km from an active MO or KS monitor, `53.5%` (`4,865,949`) live more than `20` km away, and `34.2%` (`3,108,062`) live more than `50` km away. Missouri has a larger gap (`36.7%` > `50` km, median `24.7` km) than Kansas (`28.8%` > `50` km, median `17.7` km). Boone County (Columbia, MO) is the largest completely unmonitored county (`183,610` residents averaging `173.1` km from the nearest active monitor).

## Environment and Quickstart

The pipeline runs on Python 3.12 with `pandas`, `pyarrow`, `numpy`, `scikit-learn`, `matplotlib`, `plotly`, and `jupyter` (see `requirements.txt`). All stochastic steps fix `RANDOM_STATE = 42` (`RandomForestRegressor`, `HistGradientBoostingRegressor`, and `permutation_importance`).

> **Environment note.** If this repository is synced through a cloud folder (such as iCloud Drive), a local `.venv/` can have evicted or broken packages. Use a local Python installation (for example `/opt/anaconda3/bin/python`) instead of `.venv/`.

Install dependencies into your local Python environment if needed:

```bash
python -m pip install -r requirements.txt
```

Run the full reproducible pipeline from the project root:

```bash
python src/download.py      # Downloads EPA daily_88101_2018..2025.zip into data/raw/
python src/clean.py         # Cleans 169,394 raw rows -> data/processed/daily.parquet (55,123 rows)
python src/forecast.py      # Trains models, builds forecasts.parquet, metrics tables, figures 05-10
python src/coverage.py      # Downloads Census 2020 files, builds tract_coverage.parquet, tables, figure 11
python src/dashboard.py     # Builds self-contained offline report/air_quality_dashboard.html
```

Run both automated verification suites:

```bash
python tests/test_no_leakage.py   # Temporal leakage, climatology isolation, and date-blocked CV checks
python tests/test_coverage.py     # Haversine accuracy, population totals, and monotonic coverage invariants
```

Execute the standalone presentation notebook end to end (zero imports from `src/` or `tests/`):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 notebooks/presentation.ipynb
```

Compile the LaTeX final report (requires `tectonic` or `pdflatex`):

```bash
cd report && tectonic final_report.tex
```

## Interactive Deliverable

Open `report/air_quality_dashboard.html` directly in any modern browser (Chrome, Safari, Firefox, or Edge). No local server or internet connection is required because Plotly.js and all 2025 monitor series are bundled into the file.

The explorer pairs two linked views:

1. **Active Monitors and Census Tract Coverage Gaps (left).** Maps all `22` active 2025 monitors over a toggleable layer of `2,483` Census tract centers of population colored by distance band (`<=10 km`, `10-20 km`, `20-50 km`, `>50 km`). Clicking any monitor marker selects it.
2. **Linked 2025 Forecast Timeline (right).** Displays observed daily PM2.5, the selected model forecast (`GBDT`, `Ridge`, `Random Forest`, `Persistence`, or `Seasonal`), `80%` and `95%` split-conformal bands, the `12.2` µg/m³ high-pollution reference cutoff (2024 90th percentile), and live MAE, RMSE, skill, interval coverage, and high-day counts across all five horizons (`1, 2, 3, 5, 7` days).

A banner at the top of the page states that the tool is an educational analysis rather than personal health advice and warns that unannounced smoke spikes remain unpredicted without weather inputs.

## Data Dictionary

### 1. EPA AirData Daily PM2.5 (`88101`)

- **Source:** U.S. EPA AirData Pre-Generated Daily Files, parameter `88101` (`https://aqs.epa.gov/aqsweb/airdata/download_files.html`).
- **Access date:** October 2026 (`daily_88101_2018.zip` through `daily_88101_2025.zip`).
- **License / Terms:** U.S. federal government work, public domain.
- **Cleaned table (`data/processed/daily.parquet`, `55,123` rows):**

| Column | Type | Units | Meaning |
| --- | --- | --- | --- |
| `site_id` | string | FIPS code | Zero-padded EPA monitor identifier `SS-CCC-NNNN` (`State-County-Site`). |
| `date` | datetime64 | calendar day | Local observation date (`2018-01-01` to `2025-12-31`). |
| `pm25` | float64 | µg/m³ | Daily mean PM2.5 averaged across valid regulatory instruments at the site. |
| `n_instruments` | int64 | count | Distinct Parameter Occurrence Codes (`POC`) averaged on that site-day. |
| `obs_pct` | float64 | % | Maximum reported daily observation completeness across instruments (all `>= 75%`). |
| `site_name` | string | text | EPA `Local Site Name`, falling back to street `Address` when blank. |
| `lat` | float64 | degrees N | Monitor latitude (WGS84 / NAD83 as reported by EPA). |
| `lon` | float64 | degrees E | Monitor longitude (negative in Western Hemisphere). |
| `county` | string | text | County name reported by EPA. |
| `state` | string | text | `Missouri` or `Kansas`. |
| `cbsa` | string | text | Core-Based Statistical Area name, or `Non-metro` when missing. |

- **Known limits:**
  - Uncorrected Teledyne T640 (`236`) and T640X (`238`) optical streams read `+1.20` to `+1.34` µg/m³ high relative to paired EPA-aligned streams (`636`, `638`, `736`, `738`) and are dropped in `src/clean.py`.
  - `97` cleaned monitor-days fall below `0` µg/m³ (minimum `-7.2` µg/m³ at South Broadway, St. Louis) from Thermo FDMS instrument noise on clean days. Following EPA convention, they are retained in `daily.parquet` to avoid upward bias, while learned model forecasts and conformal lower bounds are clipped at `0.0` µg/m³.
  - Several Kansas sites had multi-month outages (`21` of `24` gaps longer than `30` days are in Kansas), and three monitors opened after 2022 while three earlier monitors closed.

### 2. U.S. Census 2020 Tract Centers of Population and County Reference

- **Sources:**
  - 2020 Census Centers of Population by Census Tract (`https://www2.census.gov/geo/docs/reference/cenpop2020/tract/`): `CenPop2020_Mean_TR20.txt` (Kansas, `829` tracts) and `CenPop2020_Mean_TR29.txt` (Missouri, `1,654` tracts).
  - 2020 National County FIPS Reference (`https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt`).
- **Access date:** December 1, 2026.
- **License / Terms:** U.S. federal government work, public domain.
- **Processed coverage table (`data/processed/tract_coverage.parquet`, `2,483` rows):**

| Column | Type | Units | Meaning |
| --- | --- | --- | --- |
| `geoid` | string | 11-digit FIPS | Unique tract key `STATEFP + COUNTYFP + TRACTCE`. |
| `state_fips` | string | 2-digit FIPS | `20` (Kansas) or `29` (Missouri). |
| `state` | string | text | `Kansas` or `Missouri`. |
| `county_fips` | string | 3-digit FIPS | County FIPS code within state. |
| `county_name` | string | text | Official 2020 county or county-equivalent name. |
| `tract_code` | string | 6-digit code | Census tract identifier within county. |
| `population` | int64 | residents | 2020 Decennial Census tract population (`9,092,793` combined). |
| `lat`, `lon` | float64 | degrees | Population-weighted mean center of the tract. |
| `nearest_site_id` | string | FIPS code | `site_id` of the closest active 2025 MO or KS monitor. |
| `nearest_site_name` | string | text | Name of the closest active 2025 monitor. |
| `nearest_km` | float64 | km | Great-circle Haversine distance (`R = 6371.0` km) to the nearest active 2025 monitor. |
| `distance_band` | category | km band | Ordered bin: `<=10 km`, `10-20 km`, `20-50 km`, or `>50 km`. |

- **Known limits:**
  - Straight-line Haversine distance ignores prevailing wind, terrain, and local emission corridors.
  - Population counts come from the 2020 Census rather than 2025 intercensal estimates.
  - Only monitors inside Missouri and Kansas are included. Border tracts near out-of-state monitors (for example Illinois across from St. Louis, Oklahoma south of Joplin, or Iowa north of Missouri) may sit closer to a neighboring-state monitor than reported here.

### 3. Forecast Output Table (`data/processed/forecasts.parquet`, `351,395` rows)

| Column | Type | Units | Meaning |
| --- | --- | --- | --- |
| `site_id`, `state`, `cbsa` | string | metadata | Monitor identifier, state, and metro area. |
| `issue_date`, `target_date` | datetime64 | calendar day | Date the forecast is issued (`t`) and predicted date (`t + h`). |
| `horizon` | int64 | days | Lead time `h` in `{1, 2, 3, 5, 7}`. |
| `split` | string | label | `cal` (2024 target dates) or `test` (2025 target dates). |
| `model` | string | label | `persistence`, `seasonal`, `ridge`, `random_forest`, or `gbdt`. |
| `yhat` | float64 | µg/m³ | Point forecast (clipped at `>= 0` for learned models). |
| `lo80`, `hi80`, `lo95`, `hi95` | float64 | µg/m³ | Split-conformal `80%` and `95%` prediction bounds (`lo* >= 0`). |
| `y` | float64 | µg/m³ | Observed daily mean PM2.5 on `target_date`. |

## Repository Layout

```text
project/
├── README.md
├── video_link.txt            # Public demo video URL (Panopto)
├── requirements.txt
├── data/
│   ├── README.md             # Federal data provenance & deterministic regeneration commands
│   ├── raw/                  # Cached EPA 88101 zips (2018-2025), Census 2020 tract/county files, state shapefile
│   └── processed/            # daily.parquet, forecasts.parquet, tract_coverage.parquet
├── src/
│   ├── download.py           # Idempotent EPA AirData downloader
│   ├── clean.py              # Cleaning rules -> daily.parquet
│   ├── features.py           # Causal lag/rolling features and nearest-monitor train-only climatology
│   ├── models.py             # Baselines, RidgeCV, RF, L1 GBDT, date-blocked CV, split conformal quantiles
│   ├── forecast.py           # End-to-end training, calibration, forecasting, feature importance
│   ├── evaluate.py           # Metric tables (overall/season/state/site) and figures 05-10
│   ├── coverage.py           # Phase 5A Census tract coverage analysis, tables, and figure 11
│   └── dashboard.py          # Phase 6 offline Plotly HTML explorer builder
├── tests/
│   ├── test_no_leakage.py    # Automated future-leakage and CV-gap assertions
│   └── test_coverage.py      # Haversine and coverage-invariant assertions
├── notebooks/
│   ├── 01_eda.ipynb          # Initial exploratory profiling notebook
│   ├── 02_forecasting.ipynb  # Forecasting walkthrough notebook
│   └── presentation.ipynb    # Complete standalone presentation notebook (Sections 1-12)
└── report/
    ├── project_poster.pdf          # One-page landscape project poster
    ├── air_quality_dashboard.html  # Interactive offline map + timeline deliverable
    ├── final_report.tex / .pdf     # Compiled final project report
    ├── progress_report.tex / .pdf  # Historical progress report (October 2026)
    ├── figures/                    # Report figures 00 through 11
    └── tables/                     # Verified CSV metric and coverage tables
```

## Two-Member Presentation Split

To present and defend the codebase cleanly in a 10 to 15 minute two-member walkthrough using `notebooks/presentation.ipynb` and `report/air_quality_dashboard.html`:

- **Joe Doan (Data Cleaning, Causal Forecasting, Evaluation, and Interactive Timeline).** Owns Sections 1 to 3, Sections 5 to 10, and Section 12 of `notebooks/presentation.ipynb` plus the linked timeline side of `report/air_quality_dashboard.html`: problem framing and EPA raw audit, the `169,394 -> 55,123` cleaning funnel and T640/Excluded/POC rules, causal feature engineering and automated leakage tests (`Check 1` to `Check 3`), 2024-validated model design (nearest-monitor climatology fallback, date-blocked CV, L1 GBDT), 2025 test metrics (`GBDT` `+14.3%` skill at `h = 1`, horizon decay, L1 vs L2 POD/FAR trade-off), split-conformal coverage, and regression self-checks.
- **Kai Son (Exploratory Data Analysis, Spatial Coverage Gaps, and Interactive Map).** Owns Section 4 and Section 11 of `notebooks/presentation.ipynb` plus the map side of `report/air_quality_dashboard.html`: monitor network distribution, missingness and Kansas outages, seasonal and Flint Hills burning patterns, top-1% wildfire events, Phase 5A Haversine population-weighted coverage gaps (`53.5%` > `20` km, `34.2%` > `50` km, Boone and Jasper Counties, 2022 vs 2025 western Kansas gains), and spatial/ethical limitations.

## Generative AI Disclosure

Generative AI coding and writing assistants were used during this project for code scaffolding, refactoring, debugging browser rendering issues in `report/air_quality_dashboard.html`, LaTeX and poster layout formatting, and text-to-speech voice-over for the demo walkthrough. All raw EPA AirData and U.S. Census files were downloaded directly from public federal sources, all models and automated `pytest` verification suites were executed locally in Python, and all reported metrics, figures, and conclusions were verified directly against generated outputs by the authors.
