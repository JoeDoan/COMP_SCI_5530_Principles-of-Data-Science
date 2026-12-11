# COMP-SCI 5530: Principles of Data Science

**Author:** Du Doan  
**Course:** COMP-SCI 5530 - Principles of Data Science (UMKC)  

This repository contains coursework and assignments for COMP-SCI 5530.

---

## Repository Structure

```text
.
├── README.md
├── ICP1/                                       # In-Class Practice 1
│   ├── raw_data/
│   │   └── hepatitis.csv                       # Raw hepatitis dataset
│   ├── cleaned_data/
│   │   └── hepatitis_cleaned.csv               # Cleaned dataset
│   └── Doan_Joe_Week1_Checkpoint.ipynb         # Week 1 checkpoint notebook
├── ICP2/                                       # In-Class Practice 2
│   ├── content/                                # Raw daily and metadata tables
│   │   ├── covid_state_daily_part1.csv
│   │   ├── covid_state_daily_part2.csv
│   │   ├── state_benchmarks.csv
│   │   └── state_metadata.csv
│   ├── Doan_Joe_Week2_Checkpoint.ipynb         # Week 2 checkpoint notebook
│   ├── week2_integrated_cases.csv              # Integrated dataset export
│   └── week2_dashboard.png                     # Visual dashboard (line & bar)
├── Data_visualization/                         # Assignment 1 - Part 2
│   ├── raw_data/
│   │   └── StudentsPerformance.csv             # Stage 1: Raw student performance dataset
│   ├── cleaned_data/
│   │   └── cleaned_data.csv                    # Stage 2: Preprocessed student dataset
│   ├── src/
│   │   └── Data_Visualization.ipynb            # Visualizations & analysis notebook
│   ├── results/                                # Stage 3: Exported figures (800x600 px, 300 DPI)
│   │   ├── V1_Gender_boxplots.png
│   │   ├── V2_Test_prep_impact_on_math.png
│   │   ├── V3_Lunch_type_and_average_performance.png
│   │   ├── V4_Subject_correlations.png
│   │   └── V5_Math_vs_reading_with_trend_lines_by_test_prep.png
│   └── reports/
│       └── report.md                           # Stage 3: Visual report with interpretations
├── project/                                    # Final Project (Project 14 — Joe Doan & Kai Son)
│   ├── README.md                               # Project documentation, video link, Data Dictionary & AI disclosure
│   ├── video_link.txt                          # Public demo video URL (Panopto)
│   ├── requirements.txt                        # Python package requirements
│   ├── data/README.md                          # EPA AirData & U.S. Census data provenance and regeneration commands
│   ├── src/                                    # Reproducible download, clean, feature, forecast, coverage, dashboard pipeline
│   ├── tests/                                  # Automated leakage and spatial coverage verification tests
│   ├── notebooks/                              # EDA, forecasting walkthrough, and standalone presentation notebook
│   └── report/                                 # Project poster (PDF), final report (TeX/PDF), figures, tables, offline HTML dashboard
└── Frailty_study/                              # Assignment 1 - Part 1
    ├── data_raw/
    │   └── Frailty_Study.csv                   # Stage 1: Raw participant data
    ├── cleaned_data/
    │   └── cleaned_data.csv                    # Stage 2: Standardized & feature engineered data
    ├── src/
    │   └── Frailty_study.ipynb                 # Workflow implementation notebook
    └── reports/
        └── findings.md                         # Stage 3: Summary table & correlation findings
```

---

## ICP1 — Week 1 Checkpoint (`ICP1/`)

Introductory in-class checkpoint working with the Hepatitis dataset:
- Data loading and initial inspection
- Basic data cleaning and export of cleaned CSV

---

## ICP2 — Week 2 Checkpoint (`ICP2/`)

COVID-19 data integration, validation, rate calculations, and dashboard visualization:
- **Tasks 1–3 (Ingestion & Merge):** Loading multi-part daily case files, asserting row counts, validating many-to-one metadata join, and auditing merge indicators.
- **Tasks 4–5 (Derivations & Reshaping):** Calculating population-normalized infection rates (`cases_per_million`), positivity percentages, benchmark targets, and pivoting long-form data to wide format.
- **Tasks 6–7 (Visualization & Export):** Creating and exporting a two-panel dashboard (`week2_dashboard.png`), running integrity assertions, and exporting the final integrated dataset (`week2_integrated_cases.csv`).
- **Optional Challenge:** Reusable `audit_merge` function for key uniqueness, unmatched rows, and outer-merge diagnosis.

## Assignment 1

### 1. Frailty Study (`Frailty_study/`)

Implements a reproducible three-stage workflow analyzing physical frailty and hand grip strength among 10 female participants:
- **Unit Standardization:** Height converted to meters (`Height_m`), weight converted to kilograms (`Weight_kg`).
- **Feature Engineering:** Body Mass Index (`BMI`) calculated and rounded to 2 decimals; categorical age groups (`AgeGroup`) binned into `<30`, `30–45`, `46–60`, and `>60`.
- **Encoding:** Binary encoding for frailty indicator (`Frailty_binary`); one-hot encoding for all age categories.
- **Analysis & Findings:** Numeric summary table and Pearson correlation coefficient ($r = -0.4759$) documented in [findings.md](Frailty_study/reports/findings.md).

### 2. Student Performance Data Visualization (`Data_visualization/`)

Performs data ingestion, preprocessing, and five core visualization tasks on the Student Performance dataset:
- **V1 (Gender Boxplots):** Side-by-side boxplots comparing math and reading scores across male and female students.
- **V2 (Test Prep Impact):** KDE plot evaluating math scores by course completion status.
- **V3 (Lunch Type & Performance):** Bar chart assessing academic performance differences across lunch types.
- **V4 (Subject Correlations):** Annotated correlation matrix heatmap.
- **V5 (Math vs. Reading Trend Lines):** Scatter plot with linear regression best-fit lines by test prep cohort.

All figures exported at 300 DPI. Interpretations available in [report.md](Data_visualization/reports/report.md).

---

## Final Project — Project 14 (`project/`)

**Forecasting Air Quality and Monitor Coverage in Missouri and Kansas (2018–2025)** — *Joe Doan & Kai Son*

- **Demo Video (Panopto):** https://umsystem.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=cb7d38a9-b571-4762-bae9-b51d0118bd40 ([`project/video_link.txt`](project/video_link.txt))
- **Project Poster (1-Page PDF):** [`project/report/project_poster.pdf`](project/report/project_poster.pdf)
- **Final Report (PDF):** [`project/report/final_report.pdf`](project/report/final_report.pdf)
- **Offline Interactive Dashboard:** [`project/report/air_quality_dashboard.html`](project/report/air_quality_dashboard.html)
- **Data Cleaning (`src/clean.py`):** Reduces 169,394 raw EPA AirData PM2.5 (`88101`) rows to 55,123 unique monitor-days across 25 monitors (22 active in 2025).
- **Causal Forecasting (`src/features.py`, `src/models.py`, `src/forecast.py`):** Evaluates Persistence, Seasonal, RidgeCV, Random Forest, and L1-loss GBDT across 1–7 day horizons with split-conformal 80% and 95% intervals (`GBDT` achieves 2.455 µg/m³ MAE, +14.3% skill vs persistence on held-out 2025).
- **Spatial Coverage Gaps & Offline Explorer (`src/coverage.py`, `src/dashboard.py`):** Links 2,483 2020 U.S. Census tract centers of population (9.09M residents) to active monitors (`53.5%` > 20 km, `34.2%` > 50 km) and bundles an offline Plotly HTML explorer (`project/report/air_quality_dashboard.html`).
- **Full Documentation & Notebook:** See [project/README.md](project/README.md) and [project/notebooks/presentation.ipynb](project/notebooks/presentation.ipynb).
