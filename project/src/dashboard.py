import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.coverage import STATE_NAMES, load_state_rings
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "report" / "tables"
OUTPUT_HTML = ROOT / "report" / "air_quality_dashboard.html"

DAILY = PROCESSED / "daily.parquet"
FORECASTS = PROCESSED / "forecasts.parquet"
TRACT_COVERAGE = PROCESSED / "tract_coverage.parquet"
METRICS_OVERALL = TABLES / "metrics_overall.csv"
COVERAGE_BY_STATE = TABLES / "coverage_by_state.csv"
THRESHOLD_CSV = TABLES / "threshold.csv"

DEFAULT_SITE = "29-095-0034"
DEFAULT_MODEL = "gbdt"
DEFAULT_HORIZON = 1
MODELS = ["gbdt", "ridge", "random_forest", "persistence", "seasonal"]
MODEL_LABELS = {
    "gbdt": "GBDT",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "persistence": "Persistence",
    "seasonal": "Seasonal",
}
MODEL_COLORS = {
    "persistence": "#6b7280",
    "seasonal": "#a16207",
    "ridge": "#1f77b4",
    "random_forest": "#2ca02c",
    "gbdt": "#d62728",
}
HORIZONS = [1, 2, 3, 5, 7]
DISTANCE_BANDS = ["<=10 km", "10-20 km", "20-50 km", ">50 km"]
BAND_COLORS = {
    "<=10 km": "#2b83ba",
    "10-20 km": "#abdda4",
    "20-50 km": "#fdae61",
    ">50 km": "#d7191c",
}


def round_or_none(series: pd.Series, decimals: int = 2) -> list[float | None]:
    return [None if pd.isna(v) else round(float(v), decimals) for v in series]


def compute_slice_metrics(test_fc: pd.DataFrame, threshold: float) -> dict[str, dict[str, dict[str, dict]]]:
    pers_mae = (
        test_fc[test_fc["model"] == "persistence"]
        .assign(ae=lambda d: (d["yhat"] - d["y"]).abs())
        .groupby(["site_id", "horizon"])["ae"]
        .mean()
        .to_dict()
    )
    out: dict[str, dict[str, dict[str, dict]]] = {}
    for (site_id, model, horizon), g in test_fc.groupby(["site_id", "model", "horizon"], sort=False):
        err = g["yhat"] - g["y"]
        mae = float(err.abs().mean())
        rmse = float(np.sqrt((err**2).mean()))
        base = float(pers_mae[(site_id, horizon)])
        skill = 1.0 - mae / base if base > 0 else 0.0
        cov80 = float(g["y"].between(g["lo80"], g["hi80"]).mean())
        cov95 = float(g["y"].between(g["lo95"], g["hi95"]).mean())
        high_n = int((g["y"] >= threshold).sum())
        out.setdefault(str(site_id), {}).setdefault(str(model), {})[str(int(horizon))] = {
            "n": int(len(g)),
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "skill": round(100.0 * skill, 1),
            "cov80": round(100.0 * cov80, 1),
            "cov95": round(100.0 * cov95, 1),
            "high_day_n": high_n,
        }
    return out


def build_payload() -> dict:
    daily = pd.read_parquet(DAILY)
    forecasts = pd.read_parquet(FORECASTS)
    cov = pd.read_parquet(TRACT_COVERAGE)
    overall = pd.read_csv(METRICS_OVERALL)
    cov_state = pd.read_csv(COVERAGE_BY_STATE)
    threshold = float(pd.read_csv(THRESHOLD_CSV)["threshold"].iloc[0])

    test_fc = forecasts[forecasts["split"] == "test"].copy()
    slice_metrics = compute_slice_metrics(test_fc, threshold)

    daily_2025 = daily[daily["date"].dt.year == 2025].copy()
    monitors_df = (
        daily_2025.groupby("site_id", as_index=False)
        .agg(
            site_name=("site_name", "first"),
            state=("state", "first"),
            cbsa=("cbsa", "first"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            days=("date", "nunique"),
        )
        .sort_values(["state", "site_name"])
        .reset_index(drop=True)
    )

    monitors = []
    for row in monitors_df.itertuples(index=False):
        m = slice_metrics[row.site_id]["gbdt"]["1"]
        monitors.append(
            {
                "site_id": row.site_id,
                "site_name": row.site_name,
                "state": row.state,
                "cbsa": row.cbsa,
                "lat": round(float(row.lat), 5),
                "lon": round(float(row.lon), 5),
                "days": int(row.days),
                "gbdt_mae": m["mae"],
                "gbdt_skill": m["skill"],
                "gbdt_cov95": m["cov95"],
            }
        )

    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    obs_by_site: dict[str, list[float | None]] = {}
    for site_id, g in daily_2025.groupby("site_id"):
        s = g.set_index("date")["pm25"].reindex(dates)
        obs_by_site[str(site_id)] = round_or_none(s, 2)

    q_by_mh: dict[str, dict[str, list[float]]] = {}
    for (model, horizon), g in test_fc.groupby(["model", "horizon"], sort=False):
        q80 = float((g["hi80"] - g["yhat"]).iloc[0])
        q95 = float((g["hi95"] - g["yhat"]).iloc[0])
        q_by_mh.setdefault(str(model), {})[str(int(horizon))] = [round(q80, 3), round(q95, 3)]

    yhat_by_smh: dict[str, dict[str, dict[str, list[float | None]]]] = {}
    for (site_id, model, horizon), g in test_fc.groupby(["site_id", "model", "horizon"], sort=False):
        s = g.set_index("target_date")["yhat"].reindex(dates)
        yhat_by_smh.setdefault(str(site_id), {}).setdefault(str(model), {})[str(int(horizon))] = round_or_none(s, 2)

    tracts_by_band = []
    max_pop = max(float(cov["population"].max()), 1.0)
    for band in DISTANCE_BANDS:
        sub = cov[cov["distance_band"] == band]
        sizes = (4.2 + 7.5 * np.sqrt(sub["population"].clip(lower=0) / max_pop)).round(1).tolist()
        texts = [
            (
                f"<b>{r.county_name}, {r.state}</b><br>"
                f"2020 population: {int(r.population):,}<br>"
                f"Nearest monitor: {r.nearest_site_name}<br>"
                f"Distance: {r.nearest_km:.1f} km ({band})"
            )
            for r in sub.itertuples(index=False)
        ]
        tracts_by_band.append(
            {
                "band": band,
                "color": BAND_COLORS[band],
                "lat": sub["lat"].round(4).tolist(),
                "lon": sub["lon"].round(4).tolist(),
                "size": sizes,
                "text": texts,
            }
        )

    cal_h1 = overall[(overall["split"] == "cal") & (overall["horizon"] == 1)]
    best_model = str(cal_h1.loc[cal_h1["MAE"].idxmin(), "model"])
    test_best = overall[(overall["split"] == "test") & (overall["horizon"] == 1) & (overall["model"] == best_model)].iloc[0]
    cov_2025 = cov_state[cov_state["year"] == 2025].set_index("state")
    comb_2025 = cov_2025.loc["Combined"]
    mo_mon = int(cov_2025.loc["Missouri", "active_monitors"])
    ks_mon = int(cov_2025.loc["Kansas", "active_monitors"])
    pop_gt_20 = int(round(comb_2025["population"] * comb_2025["pct_gt_20km"] / 100.0))
    pop_gt_50 = int(round(comb_2025["population"] * comb_2025["pct_gt_50km"] / 100.0))

    kpis = {
        "active_monitors": int(comb_2025["active_monitors"]),
        "monitor_split": f"{mo_mon} MO · {ks_mon} KS",
        "best_model": MODEL_LABELS.get(best_model, best_model),
        "best_mae": round(float(test_best["MAE"]), 3),
        "best_skill": round(100.0 * float(test_best["skill_vs_persistence"]), 1),
        "pct_gt_20km": round(float(comb_2025["pct_gt_20km"]), 1),
        "pop_gt_20km_m": round(pop_gt_20 / 1e6, 2),
        "pct_gt_50km": round(float(comb_2025["pct_gt_50km"]), 1),
        "pop_gt_50km_m": round(pop_gt_50 / 1e6, 2),
        "total_pop": int(comb_2025["population"]),
    }

    return {
        "kpis": kpis,
        "threshold": round(threshold, 2),
        "default_site": DEFAULT_SITE,
        "default_model": DEFAULT_MODEL,
        "default_horizon": DEFAULT_HORIZON,
        "models": MODELS,
        "model_labels": MODEL_LABELS,
        "model_colors": MODEL_COLORS,
        "horizons": HORIZONS,
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "monitors": monitors,
        "state_borders": [
            {"lon": ring[:, 0].round(4).tolist(), "lat": ring[:, 1].round(4).tolist()}
            for ring in load_state_rings(set(STATE_NAMES))
        ],
        "tracts_by_band": tracts_by_band,
        "obs": obs_by_site,
        "q": q_by_mh,
        "yhat": yhat_by_smh,
        "metrics": slice_metrics,
    }


def render_html(payload: dict, plotly_js: str) -> str:
    kpis = payload["kpis"]
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    skill_sign = "+" if kpis["best_skill"] >= 0 else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Missouri &amp; Kansas PM2.5 Forecast &amp; Coverage Explorer</title>
  <style>
    :root {{
      --bg: #f4f6f9;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #1d4ed8;
      --warn-bg: #fffbeb;
      --warn-border: #f59e0b;
      --warn-ink: #78350f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.45;
    }}
    .page {{
      max-width: 1520px;
      margin: 0 auto;
      padding: 20px 24px 28px;
    }}
    header {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      margin-bottom: 16px;
    }}
    h1 {{
      margin: 0;
      font-size: 1.55rem;
      font-weight: 700;
      letter-spacing: -0.015em;
    }}
    .subtitle {{
      margin: 0;
      font-size: 0.94rem;
      color: var(--muted);
    }}
    .ethics-banner {{
      background: var(--warn-bg);
      border: 1px solid #fde68a;
      border-left: 4px solid var(--warn-border);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 0.86rem;
      color: var(--warn-ink);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .kpi-value {{
      margin-top: 4px;
      font-size: 1.45rem;
      font-weight: 700;
      color: var(--ink);
    }}
    .kpi-sub {{
      margin-top: 2px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .main-grid {{
      display: grid;
      grid-template-columns: minmax(420px, 1.02fr) minmax(480px, 1.18fr);
      gap: 16px;
      align-items: stretch;
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
      display: flex;
      flex-direction: column;
      min-width: 0;
    }}
    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }}
    .panel-title {{
      margin: 0;
      font-size: 1.05rem;
      font-weight: 650;
    }}
    .panel-hint {{
      margin: 0 0 8px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .toggle-label {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 0.85rem;
      font-weight: 500;
      color: var(--ink);
      cursor: pointer;
      user-select: none;
    }}
    .toggle-label input {{
      width: 15px;
      height: 15px;
      accent-color: var(--accent);
      cursor: pointer;
    }}
    .controls {{
      display: grid;
      grid-template-columns: minmax(210px, 2fr) minmax(130px, 1fr) minmax(105px, 0.8fr);
      gap: 10px;
      margin-bottom: 12px;
    }}
    .control-group {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .control-group label {{
      font-size: 0.74rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .control-group select {{
      height: 36px;
      padding: 0 10px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      background: #ffffff;
      color: var(--ink);
      font-size: 0.88rem;
    }}
    .control-group select:focus {{
      outline: 2px solid #93c5fd;
      border-color: var(--accent);
    }}
    .mini-strip {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 10px;
    }}
    .mini-card {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }}
    .mini-label {{
      font-size: 0.71rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--muted);
    }}
    .mini-value {{
      margin-top: 2px;
      font-size: 1.02rem;
      font-weight: 700;
      color: var(--ink);
    }}
    .chart-box {{
      width: 100%;
      flex: 1 1 auto;
      min-height: 470px;
    }}
    footer {{
      margin-top: 16px;
      font-size: 0.8rem;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }}
    @media (max-width: 1080px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .main-grid {{ grid-template-columns: 1fr; }}
      .mini-strip {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    }}
    @media (max-width: 640px) {{
      .kpi-grid {{ grid-template-columns: 1fr; }}
      .controls {{ grid-template-columns: 1fr; }}
      .mini-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <h1>Missouri &amp; Kansas Daily PM2.5 Forecast &amp; Monitor Coverage Explorer</h1>
        <p class="subtitle">2025 test-year multi-horizon forecasts with split-conformal intervals and 2020 US Census tract monitor distance gaps.</p>
      </div>
      <div class="ethics-banner">
        <strong>Notice:</strong> Educational air-quality analysis for Missouri and Kansas EPA monitors. Not personal health advice; sudden smoke and burn spikes remain unpredicted without weather inputs.
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Active 2025 Monitors</div>
        <div class="kpi-value">{kpis["active_monitors"]}</div>
        <div class="kpi-sub">{kpis["monitor_split"]} (EPA parameter 88101)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Best h=1 Model ({kpis["best_model"]})</div>
        <div class="kpi-value">{kpis["best_mae"]:.3f} &micro;g/m&sup3;</div>
        <div class="kpi-sub">{skill_sign}{kpis["best_skill"]:.1f}% test MAE skill vs persistence</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">MO &amp; KS Residents &gt; 20 km</div>
        <div class="kpi-value">{kpis["pct_gt_20km"]:.1f}%</div>
        <div class="kpi-sub">{kpis["pop_gt_20km_m"]:.2f}M of {kpis["total_pop"]:,} residents</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">MO &amp; KS Residents &gt; 50 km</div>
        <div class="kpi-value">{kpis["pct_gt_50km"]:.1f}%</div>
        <div class="kpi-sub">{kpis["pop_gt_50km_m"]:.2f}M residents in rural coverage gaps</div>
      </div>
    </section>

    <main class="main-grid">
      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Active Monitors &amp; Census Tract Coverage Gaps</h2>
          <label class="toggle-label">
            <input type="checkbox" id="toggle-tracts" checked />
            Show Census tract coverage gaps
          </label>
        </div>
        <p class="panel-hint">Click any monitor marker to inspect its 2025 forecast timeline and interval coverage.</p>
        <div id="map-chart" class="chart-box"></div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Linked 2025 Forecast Timeline</h2>
          <span id="site-meta" class="panel-hint" style="margin:0;"></span>
        </div>

        <div class="controls">
          <div class="control-group">
            <label for="site-select">Monitor</label>
            <select id="site-select"></select>
          </div>
          <div class="control-group">
            <label for="model-select">Model</label>
            <select id="model-select"></select>
          </div>
          <div class="control-group">
            <label for="horizon-select">Horizon</label>
            <select id="horizon-select"></select>
          </div>
        </div>

        <div class="mini-strip">
          <div class="mini-card">
            <div class="mini-label">MAE</div>
            <div class="mini-value" id="m-mae">--</div>
          </div>
          <div class="mini-card">
            <div class="mini-label">RMSE</div>
            <div class="mini-value" id="m-rmse">--</div>
          </div>
          <div class="mini-card">
            <div class="mini-label">Skill vs Pers.</div>
            <div class="mini-value" id="m-skill">--</div>
          </div>
          <div class="mini-card">
            <div class="mini-label">80% / 95% Cov.</div>
            <div class="mini-value" id="m-cov">--</div>
          </div>
          <div class="mini-card">
            <div class="mini-label">High-day n</div>
            <div class="mini-value" id="m-high">--</div>
          </div>
        </div>

        <div id="timeline-chart" class="chart-box"></div>
      </section>
    </main>

    <footer>
      <span>Data: EPA AQS Daily PM2.5 (88101, 2018-2025) &amp; US Census 2020 Tract Centers of Population (MO, KS).</span>
      <span>High-pollution reference cutoff: {payload["threshold"]:.1f} &micro;g/m&sup3; (2024 90th percentile). Self-contained offline build.</span>
    </footer>
  </div>

  <script>{plotly_js}</script>
  <script id="dashboard-app">
    (function () {{
      const DATA = {data_json};
      const monitorById = Object.fromEntries(DATA.monitors.map((m) => [m.site_id, m]));

      const state = {{
        siteId: DATA.default_site,
        model: DATA.default_model,
        horizon: String(DATA.default_horizon),
        showTracts: true,
      }};

      const siteSelect = document.getElementById("site-select");
      const modelSelect = document.getElementById("model-select");
      const horizonSelect = document.getElementById("horizon-select");
      const toggleTracts = document.getElementById("toggle-tracts");
      const siteMeta = document.getElementById("site-meta");
      const mapEl = document.getElementById("map-chart");
      const timelineEl = document.getElementById("timeline-chart");

      function hexToRgba(hex, alpha) {{
        const clean = hex.replace("#", "");
        const r = parseInt(clean.slice(0, 2), 16);
        const g = parseInt(clean.slice(2, 4), 16);
        const b = parseInt(clean.slice(4, 6), 16);
        return `rgba(${{r}},${{g}},${{b}},${{alpha}})`;
      }}

      function populateControls() {{
        for (const m of DATA.monitors) {{
          const opt = document.createElement("option");
          opt.value = m.site_id;
          const abbr = m.state === "Missouri" ? "MO" : "KS";
          opt.textContent = `${{m.site_name}} (${{abbr}})`;
          siteSelect.appendChild(opt);
        }}
        for (const model of DATA.models) {{
          const opt = document.createElement("option");
          opt.value = model;
          opt.textContent = DATA.model_labels[model] || model;
          modelSelect.appendChild(opt);
        }}
        for (const h of DATA.horizons) {{
          const opt = document.createElement("option");
          opt.value = String(h);
          opt.textContent = `h = ${{h}} day${{h === 1 ? "" : "s"}}`;
          horizonSelect.appendChild(opt);
        }}
        siteSelect.value = state.siteId;
        modelSelect.value = state.model;
        horizonSelect.value = state.horizon;
      }}

      function buildMonitorTooltip(m) {{
        const sign = m.gbdt_skill >= 0 ? "+" : "";
        return (
          `<b>${{m.site_name}}</b> (${{m.site_id}})<br>` +
          `${{m.state}} · ${{m.cbsa}}<br>` +
          `2025 GBDT h=1 MAE: ${{m.gbdt_mae.toFixed(2)}} µg/m³<br>` +
          `Skill vs persistence: ${{sign}}${{m.gbdt_skill.toFixed(1)}}%<br>` +
          `95% interval coverage: ${{m.gbdt_cov95.toFixed(1)}}%`
        );
      }}

      function initMap() {{
        const traces = [];
        for (const ring of DATA.state_borders) {{
          traces.push({{
            type: "scatter",
            mode: "lines",
            x: ring.lon,
            y: ring.lat,
            fill: "toself",
            fillcolor: "#f8fafc",
            line: {{ color: "#64748b", width: 1.4 }},
            hoverinfo: "skip",
            showlegend: false,
          }});
        }}
        for (const band of DATA.tracts_by_band) {{
          traces.push({{
            type: "scatter",
            mode: "markers",
            name: band.band,
            x: band.lon,
            y: band.lat,
            text: band.text,
            hovertemplate: "%{{text}}<extra></extra>",
            visible: state.showTracts ? true : false,
            marker: {{
              size: band.size,
              color: band.color,
              opacity: 0.78,
              line: {{ width: 0 }},
            }},
          }});
        }}

        traces.push({{
          type: "scatter",
          mode: "markers",
          name: "Active 2025 monitors (22)",
          x: DATA.monitors.map((m) => m.lon),
          y: DATA.monitors.map((m) => m.lat),
          customdata: DATA.monitors.map((m) => m.site_id),
          text: DATA.monitors.map(buildMonitorTooltip),
          hovertemplate: "%{{text}}<extra></extra>",
          marker: {{
            size: 11,
            symbol: "circle",
            color: "#111827",
            line: {{ color: "#facc15", width: 2 }},
          }},
        }});

        const sel = monitorById[state.siteId];
        traces.push({{
          type: "scatter",
          mode: "markers",
          name: "Selected monitor",
          x: [sel.lon],
          y: [sel.lat],
          customdata: [sel.site_id],
          text: [buildMonitorTooltip(sel)],
          hovertemplate: "%{{text}}<extra></extra>",
          marker: {{
            size: 17,
            symbol: "star",
            color: "#facc15",
            line: {{ color: "#111827", width: 1.8 }},
          }},
        }});

        const layout = {{
          margin: {{ l: 8, r: 8, t: 8, b: 44 }},
          paper_bgcolor: "#ffffff",
          plot_bgcolor: "#ffffff",
          hovermode: "closest",
          legend: {{
            orientation: "h",
            x: 0.0,
            y: -0.02,
            xanchor: "left",
            yanchor: "top",
            font: {{ size: 11 }},
          }},
          xaxis: {{
            range: [-102.6, -88.6],
            showgrid: false,
            zeroline: false,
            showticklabels: false,
            fixedrange: true,
          }},
          yaxis: {{
            range: [35.5, 41.2],
            scaleanchor: "x",
            scaleratio: 1.278,
            showgrid: false,
            zeroline: false,
            showticklabels: false,
            fixedrange: true,
          }},
          annotations: [
            {{
              x: -98.4,
              y: 40.45,
              text: "KANSAS",
              showarrow: false,
              font: {{ size: 11, color: "#64748b" }},
            }},
            {{
              x: -92.4,
              y: 40.95,
              text: "MISSOURI",
              showarrow: false,
              font: {{ size: 11, color: "#64748b" }},
            }},
          ],
        }};

        Plotly.newPlot(mapEl, traces, layout, {{ responsive: true, displaylogo: false }});

        mapEl.on("plotly_click", (evt) => {{
          if (!evt || !evt.points || !evt.points.length) return;
          const hit = evt.points.find((p) => p.customdata && monitorById[p.customdata]);
          if (hit) {{
            selectSite(hit.customdata);
            return;
          }}
          const pt = evt.points[0];
          if (typeof pt.x === "number" && typeof pt.y === "number") {{
            let bestId = null;
            let bestD2 = 0.16 * 0.16;
            for (const m of DATA.monitors) {{
              const d2 = (m.lon - pt.x) ** 2 + (m.lat - pt.y) ** 2;
              if (d2 < bestD2) {{
                bestD2 = d2;
                bestId = m.site_id;
              }}
            }}
            if (bestId) selectSite(bestId);
          }}
        }});
      }}

      function updateMapSelection() {{
        const sel = monitorById[state.siteId];
        const selectedTraceIndex = DATA.state_borders.length + DATA.tracts_by_band.length + 1;
        Plotly.restyle(
          mapEl,
          {{
            x: [[sel.lon]],
            y: [[sel.lat]],
            customdata: [[sel.site_id]],
            text: [[buildMonitorTooltip(sel)]],
          }},
          [selectedTraceIndex]
        );
      }}

      function updateTractVisibility() {{
        const offset = DATA.state_borders.length;
        const indices = DATA.tracts_by_band.map((_, idx) => offset + idx);
        Plotly.restyle(mapEl, {{ visible: state.showTracts }}, indices);
      }}

      function updateTimeline() {{
        const mon = monitorById[state.siteId];
        const model = state.model;
        const h = state.horizon;
        const mStats = DATA.metrics[state.siteId][model][h];
        const yhat = DATA.yhat[state.siteId][model][h];
        const obs = DATA.obs[state.siteId];
        const [q80, q95] = DATA.q[model][h];

        const lo95 = yhat.map((v) => (v === null ? null : Math.max(0, Number((v - q95).toFixed(2)))));
        const hi95 = yhat.map((v) => (v === null ? null : Number((v + q95).toFixed(2))));
        const lo80 = yhat.map((v) => (v === null ? null : Math.max(0, Number((v - q80).toFixed(2)))));
        const hi80 = yhat.map((v) => (v === null ? null : Number((v + q80).toFixed(2))));

        const color = DATA.model_colors[model] || "#1f77b4";
        const modelLabel = DATA.model_labels[model] || model;

        siteMeta.textContent = `${{mon.site_id}} · ${{mon.cbsa}} · ${{mon.days}} observed days in 2025`;
        document.getElementById("m-mae").textContent = `${{mStats.mae.toFixed(2)}} µg/m³`;
        document.getElementById("m-rmse").textContent = `${{mStats.rmse.toFixed(2)}} µg/m³`;
        const sign = mStats.skill >= 0 ? "+" : "";
        document.getElementById("m-skill").textContent = `${{sign}}${{mStats.skill.toFixed(1)}}%`;
        document.getElementById("m-cov").textContent = `${{mStats.cov80.toFixed(1)}}% / ${{mStats.cov95.toFixed(1)}}%`;
        document.getElementById("m-high").textContent = `${{mStats.high_day_n}} / ${{mStats.n}}`;

        const traces = [
          {{
            type: "scatter",
            mode: "lines",
            name: "95% band",
            x: DATA.dates,
            y: lo95,
            line: {{ width: 0 }},
            connectgaps: true,
            hoverinfo: "skip",
            showlegend: false,
          }},
          {{
            type: "scatter",
            mode: "lines",
            name: "95% interval",
            x: DATA.dates,
            y: hi95,
            fill: "tonexty",
            fillcolor: hexToRgba(color, 0.13),
            line: {{ width: 0 }},
            connectgaps: true,
            hoverinfo: "skip",
          }},
          {{
            type: "scatter",
            mode: "lines",
            name: "80% band",
            x: DATA.dates,
            y: lo80,
            line: {{ width: 0 }},
            connectgaps: true,
            hoverinfo: "skip",
            showlegend: false,
          }},
          {{
            type: "scatter",
            mode: "lines",
            name: "80% interval",
            x: DATA.dates,
            y: hi80,
            fill: "tonexty",
            fillcolor: hexToRgba(color, 0.24),
            line: {{ width: 0 }},
            connectgaps: true,
            hoverinfo: "skip",
          }},
          {{
            type: "scatter",
            mode: "lines",
            name: "Observed PM2.5",
            x: DATA.dates,
            y: obs,
            line: {{ color: "#111827", width: 1.5 }},
            connectgaps: false,
            hovertemplate: "Observed: %{{y:.2f}} µg/m³<extra></extra>",
          }},
          {{
            type: "scatter",
            mode: "lines",
            name: `${{modelLabel}} (h=${{h}})`,
            x: DATA.dates,
            y: yhat,
            line: {{ color: color, width: 1.7 }},
            connectgaps: false,
            hovertemplate: `${{modelLabel}}: %{{y:.2f}} µg/m³<extra></extra>`,
          }},
        ];

        const layout = {{
          margin: {{ l: 52, r: 16, t: 20, b: 44 }},
          paper_bgcolor: "#ffffff",
          plot_bgcolor: "#ffffff",
          hovermode: "x unified",
          xaxis: {{
            title: "2025 target date",
            showgrid: true,
            gridcolor: "#f1f5f9",
          }},
          yaxis: {{
            title: "Daily PM2.5 (µg/m³)",
            rangemode: "tozero",
            showgrid: true,
            gridcolor: "#e2e8f0",
          }},
          legend: {{
            orientation: "h",
            x: 0.0,
            y: 1.08,
            xanchor: "left",
            yanchor: "bottom",
            font: {{ size: 11 }},
          }},
          shapes: [
            {{
              type: "line",
              xref: "paper",
              x0: 0,
              x1: 1,
              yref: "y",
              y0: DATA.threshold,
              y1: DATA.threshold,
              line: {{ color: "#b45309", width: 1.4, dash: "dash" }},
            }},
          ],
          annotations: [
            {{
              xref: "paper",
              x: 0.99,
              xanchor: "right",
              yref: "y",
              y: DATA.threshold,
              yshift: 8,
              text: `High-pollution cutoff (${{DATA.threshold.toFixed(1)}} µg/m³)`,
              showarrow: false,
              font: {{ size: 10.5, color: "#92400e" }},
              bgcolor: "rgba(255,255,255,0.8)",
            }},
          ],
        }};

        Plotly.react(timelineEl, traces, layout, {{ responsive: true, displaylogo: false }});
      }}

      function selectSite(siteId) {{
        state.siteId = siteId;
        siteSelect.value = siteId;
        updateMapSelection();
        updateTimeline();
      }}

      populateControls();
      initMap();
      updateTimeline();

      siteSelect.addEventListener("change", (e) => selectSite(e.target.value));
      modelSelect.addEventListener("change", (e) => {{
        state.model = e.target.value;
        updateTimeline();
      }});
      horizonSelect.addEventListener("change", (e) => {{
        state.horizon = e.target.value;
        updateTimeline();
      }});
      toggleTracts.addEventListener("change", (e) => {{
        state.showTracts = e.target.checked;
        updateTractVisibility();
      }});
    }})();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    html = render_html(payload, get_plotlyjs())
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    size_mb = OUTPUT_HTML.stat().st_size / 1e6
    print(f"wrote {OUTPUT_HTML.relative_to(ROOT)} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
