# Data Provenance and Regeneration Guide

Large raw EPA archives and derived Parquet files are excluded from Git tracking via `.gitignore` and regenerate deterministically from public federal sources.

## Public Federal Sources

1. **U.S. EPA AirData Daily PM2.5 (Parameter `88101`, 2018–2025)**
   - Portal: `https://aqs.epa.gov/aqsweb/airdata/download_files.html`
   - Files cached into `data/raw/`: `daily_88101_2018.zip` through `daily_88101_2025.zip`
   - Scope: Regulatory Federal Reference and Equivalent Method (FRM/FEM) daily summaries for Missouri (`STATEFP = 29`) and Kansas (`STATEFP = 20`). Non-regulatory parameter `88502` is excluded.

2. **U.S. Census Bureau 2020 Tract Centers of Population and Reference Geography**
   - Portal: `https://www2.census.gov/geo/docs/reference/cenpop2020/tract/`
   - Files cached into `data/raw/census/`: `CenPop2020_Mean_TR20.txt` (Kansas, 829 tracts), `CenPop2020_Mean_TR29.txt` (Missouri, 1,654 tracts), `national_county2020.txt`, and `cb_2023_us_state_20m.zip` (2023 state boundary shapefile).

## Regenerate All Local Data Artifacts

Run from the `project/` directory:

```bash
python src/download.py   # Cache EPA daily_88101_2018..2025.zip into data/raw/
python src/clean.py      # Build data/processed/daily.parquet (55,123 monitor-days)
python src/forecast.py   # Build data/processed/forecasts.parquet (351,395 forecasts)
python src/coverage.py   # Cache Census files and build data/processed/tract_coverage.parquet (2,483 tracts)
```

All summary tables derived from these files are already committed in `report/tables/` for direct inspection.
