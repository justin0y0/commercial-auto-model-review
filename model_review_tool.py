from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean, median


MODELS = {
    "with_interaction": {
        "label": "With interaction",
        "column": "predictions_w_interaction",
        "color": "#007f79",
    },
    "without_interaction": {
        "label": "Without interaction",
        "column": "predictions_wo_interaction",
        "color": "#ff6b5f",
    },
}

FEATURES = {
    "driver_age": {
        "label": "Driver age",
        "bins": [
            ("Under 25", lambda value: value < 25),
            ("25 to 34", lambda value: 25 <= value < 35),
            ("35 to 44", lambda value: 35 <= value < 45),
            ("45 to 54", lambda value: 45 <= value < 55),
            ("55 to 64", lambda value: 55 <= value < 65),
            ("65+", lambda value: value >= 65),
        ],
    },
    "vehicle_age": {
        "label": "Vehicle age",
        "bins": [
            ("Below 0", lambda value: value < 0),
            ("0 to 2", lambda value: 0 <= value < 2),
            ("2 to 5", lambda value: 2 <= value < 5),
            ("5 to 10", lambda value: 5 <= value < 10),
            ("10+", lambda value: value >= 10),
        ],
    },
    "prior_loss_score": {
        "label": "Prior loss score",
        "bins": [
            ("Below 0", lambda value: value < 0),
            ("0 to 0.02", lambda value: 0 <= value < 0.02),
            ("0.02 to 0.05", lambda value: 0.02 <= value < 0.05),
            ("0.05 to 0.10", lambda value: 0.05 <= value < 0.10),
            ("0.10+", lambda value: value >= 0.10),
        ],
    },
    "external_variable": {
        "label": "External variable",
        "bins": [
            ("Below -1.5", lambda value: value < -1.5),
            ("-1.5 to -0.5", lambda value: -1.5 <= value < -0.5),
            ("-0.5 to 0.5", lambda value: -0.5 <= value < 0.5),
            ("0.5 to 1.5", lambda value: 0.5 <= value < 1.5),
            ("1.5+", lambda value: value >= 1.5),
        ],
    },
    "age_x_vehicle_age": {
        "label": "Age x vehicle age",
        "bins": [
            ("Below 0", lambda value: value < 0),
            ("0", lambda value: value == 0),
            ("0 to 25", lambda value: 0 < value < 25),
            ("25 to 100", lambda value: 25 <= value < 100),
            ("100+", lambda value: value >= 100),
        ],
    },
}

REQUIRED_COLUMNS = [
    "driver_age",
    "vehicle_age",
    "prior_loss_score",
    "external_variable",
    "age_x_vehicle_age",
    "loss",
    "predictions_w_interaction",
    "predictions_wo_interaction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a commercial auto model review dashboard.")
    parser.add_argument(
        "--input",
        default="data/model_dataset.csv",
        help="Path to the model dataset CSV.",
    )
    parser.add_argument(
        "--output",
        default="outputs/model_review_dashboard.html",
        help="Path for the generated HTML dashboard.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            parsed: dict[str, float] = {}
            for column in REQUIRED_COLUMNS:
                try:
                    parsed[column] = float(row[column])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numeric value in {column} at row {row_number}") from exc
            rows.append(parsed)

    if not rows:
        raise ValueError("Input file contains no data rows.")
    return rows


def evaluate_model(rows: list[dict[str, float]], prediction_column: str) -> dict[str, float]:
    n = len(rows)
    actual_total = sum(row["loss"] for row in rows)
    predicted_total = sum(row[prediction_column] for row in rows)
    absolute_error = sum(abs(row["loss"] - row[prediction_column]) for row in rows)
    squared_error = sum((row["loss"] - row[prediction_column]) ** 2 for row in rows)

    return {
        "n": n,
        "actual_total": actual_total,
        "predicted_total": predicted_total,
        "mean_actual": actual_total / n,
        "mean_prediction": predicted_total / n,
        "mae": absolute_error / n,
        "rmse": math.sqrt(squared_error / n),
        "wape": absolute_error / actual_total if actual_total else 0,
        "bias_pct": (predicted_total / actual_total - 1) if actual_total else 0,
        "max_prediction": max(row[prediction_column] for row in rows),
    }


def describe_column(rows: list[dict[str, float]], column: str) -> dict[str, float]:
    values = [row[column] for row in rows]
    ordered = sorted(values)
    return {
        "mean": mean(values),
        "median": median(values),
        "min": ordered[0],
        "p10": percentile(ordered, 0.10),
        "p90": percentile(ordered, 0.90),
        "max": ordered[-1],
    }


def percentile(ordered_values: list[float], pct: float) -> float:
    if not ordered_values:
        return 0
    index = pct * (len(ordered_values) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered_values[lower]
    return ordered_values[lower] + (ordered_values[upper] - ordered_values[lower]) * (index - lower)


def split_deciles(rows: list[dict[str, float]], prediction_column: str) -> list[dict[str, float]]:
    ordered = sorted(rows, key=lambda row: row[prediction_column])
    size = len(ordered) / 10
    deciles: list[dict[str, float]] = []
    for bucket in range(10):
        start = round(bucket * size)
        end = round((bucket + 1) * size)
        group = ordered[start:end]
        deciles.append(
            {
                "bucket": bucket + 1,
                "avg_actual": mean(row["loss"] for row in group),
                "avg_predicted": mean(row[prediction_column] for row in group),
                "count": len(group),
            }
        )
    return deciles


def lift_curve(rows: list[dict[str, float]], prediction_column: str) -> list[dict[str, float]]:
    ordered = sorted(rows, key=lambda row: row[prediction_column], reverse=True)
    total_loss = sum(row["loss"] for row in rows)
    cumulative_loss = 0.0
    curve: list[dict[str, float]] = []
    size = len(ordered) / 10
    for bucket in range(10):
        start = round(bucket * size)
        end = round((bucket + 1) * size)
        cumulative_loss += sum(row["loss"] for row in ordered[start:end])
        population_pct = (bucket + 1) / 10
        curve.append(
            {
                "population_pct": population_pct,
                "captured_loss_pct": cumulative_loss / total_loss if total_loss else 0,
                "baseline_pct": population_pct,
            }
        )
    return curve


def segment_rows(rows: list[dict[str, float]]) -> dict[str, list[dict[str, float]]]:
    output: dict[str, list[dict[str, float]]] = {}
    for feature, config in FEATURES.items():
        feature_segments: list[dict[str, float]] = []
        for label, predicate in config["bins"]:
            group = [row for row in rows if predicate(row[feature])]
            if not group:
                continue
            with_metrics = evaluate_model(group, MODELS["with_interaction"]["column"])
            without_metrics = evaluate_model(group, MODELS["without_interaction"]["column"])
            feature_segments.append(
                {
                    "segment": label,
                    "count": len(group),
                    "avg_actual": mean(row["loss"] for row in group),
                    "rmse_with": with_metrics["rmse"],
                    "rmse_without": without_metrics["rmse"],
                    "mae_with": with_metrics["mae"],
                    "mae_without": without_metrics["mae"],
                    "bias_with": with_metrics["bias_pct"],
                    "bias_without": without_metrics["bias_pct"],
                    "rmse_improvement": without_metrics["rmse"] - with_metrics["rmse"],
                }
            )
        output[feature] = feature_segments
    return output


def data_quality(rows: list[dict[str, float]]) -> list[dict[str, str | int]]:
    checks = [
        {
            "label": "Driver age below 16",
            "count": sum(row["driver_age"] < 16 for row in rows),
            "note": "Potential eligibility or data-entry issue.",
        },
        {
            "label": "Vehicle age below 0",
            "count": sum(row["vehicle_age"] < 0 for row in rows),
            "note": "Negative vehicle ages need lineage review.",
        },
        {
            "label": "Prior loss score outside 0 to 1",
            "count": sum(row["prior_loss_score"] < 0 or row["prior_loss_score"] > 1 for row in rows),
            "note": "Field description says bounded between 0 and 1.",
        },
        {
            "label": "Negative loss values",
            "count": sum(row["loss"] < 0 for row in rows),
            "note": "Would be unexpected for observed liability loss.",
        },
        {
            "label": "Non-positive predictions",
            "count": sum(
                row["predictions_w_interaction"] <= 0 or row["predictions_wo_interaction"] <= 0
                for row in rows
            ),
            "note": "Predicted loss should usually be positive.",
        },
    ]
    return checks


def disagreement_examples(rows: list[dict[str, float]], limit: int = 40) -> list[dict[str, float]]:
    sorted_rows = sorted(
        rows,
        key=lambda row: abs(row["predictions_w_interaction"] - row["predictions_wo_interaction"]),
        reverse=True,
    )
    examples = []
    for row in sorted_rows[:limit]:
        examples.append(
            {
                "driver_age": row["driver_age"],
                "vehicle_age": row["vehicle_age"],
                "prior_loss_score": row["prior_loss_score"],
                "external_variable": row["external_variable"],
                "age_x_vehicle_age": row["age_x_vehicle_age"],
                "loss": row["loss"],
                "with_interaction": row["predictions_w_interaction"],
                "without_interaction": row["predictions_wo_interaction"],
                "difference": row["predictions_w_interaction"] - row["predictions_wo_interaction"],
            }
        )
    return examples


def make_review(rows: list[dict[str, float]]) -> dict[str, object]:
    model_metrics = {
        key: evaluate_model(rows, model["column"])
        for key, model in MODELS.items()
    }
    with_metrics = model_metrics["with_interaction"]
    without_metrics = model_metrics["without_interaction"]
    mae_improvement = (without_metrics["mae"] - with_metrics["mae"]) / without_metrics["mae"]
    rmse_improvement = (without_metrics["rmse"] - with_metrics["rmse"]) / without_metrics["rmse"]

    return {
        "models": MODELS,
        "metrics": model_metrics,
        "dataset": {
            "rows": len(rows),
            "nonzero_loss_count": sum(row["loss"] > 0 for row in rows),
            "actual_total": sum(row["loss"] for row in rows),
            "columns": {column: describe_column(rows, column) for column in REQUIRED_COLUMNS},
        },
        "calibration": {
            key: split_deciles(rows, model["column"])
            for key, model in MODELS.items()
        },
        "lift": {
            key: lift_curve(rows, model["column"])
            for key, model in MODELS.items()
        },
        "segments": segment_rows(rows),
        "segment_labels": {feature: config["label"] for feature, config in FEATURES.items()},
        "quality": data_quality(rows),
        "disagreements": disagreement_examples(rows),
        "summary": {
            "recommended_model": "with_interaction" if with_metrics["rmse"] <= without_metrics["rmse"] else "without_interaction",
            "mae_improvement": mae_improvement,
            "rmse_improvement": rmse_improvement,
            "bias_gap": with_metrics["bias_pct"] - without_metrics["bias_pct"],
        },
    }


def format_currency(value: float) -> str:
    abs_value = abs(value)
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:,.1f}M"
    if abs_value >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.0f}"


def render_dashboard(review: dict[str, object]) -> str:
    metrics = review["metrics"]
    with_metrics = metrics["with_interaction"]
    without_metrics = metrics["without_interaction"]
    summary = review["summary"]
    quality_issues = sum(item["count"] for item in review["quality"])
    data_json = json.dumps(review, separators=(",", ":"))

    metric_cards = [
        ("Recommended model", "With interaction", f"{summary['rmse_improvement'] * 100:.1f}% lower RMSE"),
        ("Actual total loss", format_currency(review["dataset"]["actual_total"]), f"{review['dataset']['nonzero_loss_count']:,} non-zero losses"),
        ("MAE improvement", f"{summary['mae_improvement'] * 100:.1f}%", "Lower average absolute error"),
        ("Data quality flags", f"{quality_issues:,}", "Rows or checks needing review"),
    ]

    card_html = "\n".join(
        f"""
        <article class="metric-card">
          <span>{html.escape(label)}</span>
          <strong>{html.escape(value)}</strong>
          <small>{html.escape(note)}</small>
        </article>
        """
        for label, value, note in metric_cards
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Commercial Auto Model Review</title>
  <style>
    :root {{
      color-scheme: light;
      --paper: #fbfbf8;
      --panel: #ffffff;
      --soft: #edf7f4;
      --ink: #151716;
      --muted: #65706d;
      --line: #dfe8e4;
      --teal: #007f79;
      --teal-dark: #005d59;
      --coral: #ff6b5f;
      --amber: #f4b942;
      --green: #58b985;
      --shadow: 0 20px 55px rgba(21, 23, 22, 0.12);
      --radius: 8px;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      min-height: 100vh;
      background:
        linear-gradient(135deg, rgba(216, 243, 235, 0.9), rgba(255, 255, 255, 0) 32%),
        linear-gradient(300deg, rgba(255, 107, 95, 0.08), rgba(255, 255, 255, 0) 24%),
        var(--paper);
      color: var(--ink);
    }}

    button, select {{ font: inherit; }}

    .layout {{
      display: grid;
      grid-template-columns: 280px minmax(0, 1fr);
      min-height: 100vh;
    }}

    .sidebar {{
      position: sticky;
      top: 0;
      height: 100vh;
      padding: 26px 22px;
      border-right: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.78);
      backdrop-filter: blur(18px);
      display: flex;
      flex-direction: column;
      gap: 24px;
    }}

    .brand {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}

    .mark {{
      width: 42px;
      height: 42px;
      border-radius: 12px;
      display: grid;
      place-items: center;
      color: white;
      background: linear-gradient(135deg, var(--teal), #37aaa0);
      font-weight: 900;
      box-shadow: 0 12px 28px rgba(0, 127, 121, 0.28);
    }}

    .brand h1 {{
      margin: 0;
      font-size: 1rem;
      line-height: 1.15;
    }}

    .brand p {{
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 0.82rem;
    }}

    .nav {{
      display: grid;
      gap: 8px;
    }}

    .nav a {{
      color: var(--muted);
      text-decoration: none;
      border-radius: var(--radius);
      padding: 10px 12px;
      font-weight: 800;
      font-size: 0.9rem;
    }}

    .nav a:hover {{
      background: var(--soft);
      color: var(--teal-dark);
    }}

    .side-note {{
      margin-top: auto;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 14px;
      background: white;
      color: var(--muted);
      line-height: 1.5;
      font-size: 0.86rem;
    }}

    main {{
      padding: 30px;
      display: grid;
      gap: 22px;
      align-content: start;
    }}

    .hero {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 300px;
      gap: 24px;
      align-items: end;
    }}

    .eyebrow {{
      margin: 0 0 10px;
      color: var(--teal-dark);
      font-weight: 900;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}

    .hero h2 {{
      margin: 0;
      max-width: 900px;
      font-size: 2.25rem;
      line-height: 1.08;
    }}

    .hero p {{
      margin: 14px 0 0;
      max-width: 760px;
      color: var(--muted);
      line-height: 1.65;
    }}

    .decision-card {{
      border: 1px solid rgba(0, 127, 121, 0.2);
      border-radius: var(--radius);
      padding: 18px;
      background: linear-gradient(135deg, rgba(216, 243, 235, 0.95), #fff);
      box-shadow: var(--shadow);
    }}

    .decision-card span {{
      color: var(--teal-dark);
      font-size: 0.78rem;
      font-weight: 900;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}

    .decision-card strong {{
      display: block;
      margin-top: 8px;
      font-size: 1.35rem;
    }}

    .decision-card p {{
      margin: 8px 0 0;
      color: var(--muted);
      line-height: 1.5;
      font-size: 0.9rem;
    }}

    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(150px, 1fr));
      gap: 14px;
    }}

    .metric-card, .panel {{
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: rgba(255, 255, 255, 0.88);
      box-shadow: 0 12px 32px rgba(21, 23, 22, 0.07);
    }}

    .metric-card {{
      padding: 16px;
    }}

    .metric-card span, .panel-label {{
      display: block;
      color: var(--muted);
      font-size: 0.78rem;
      font-weight: 900;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}

    .metric-card strong {{
      display: block;
      margin-top: 10px;
      font-size: 1.65rem;
      line-height: 1;
    }}

    .metric-card small {{
      display: block;
      margin-top: 8px;
      color: var(--muted);
      font-size: 0.84rem;
    }}

    .panel {{
      padding: 18px;
      min-width: 0;
    }}

    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 14px;
      margin-bottom: 12px;
    }}

    .panel h3 {{
      margin: 6px 0 0;
      font-size: 1.08rem;
    }}

    .panel-copy {{
      margin: 6px 0 0;
      color: var(--muted);
      line-height: 1.5;
      font-size: 0.9rem;
    }}

    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }}

    .chart {{
      width: 100%;
      height: 310px;
      display: block;
    }}

    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      color: var(--muted);
      font-size: 0.84rem;
      font-weight: 800;
    }}

    .legend i {{
      display: inline-flex;
      width: 10px;
      height: 10px;
      border-radius: 999px;
      margin-right: 6px;
    }}

    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }}

    select {{
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 9px 10px;
      background: white;
      color: var(--ink);
      outline: none;
      font-weight: 800;
    }}

    .table-wrap {{
      width: 100%;
      overflow-x: auto;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 760px;
    }}

    th, td {{
      padding: 11px 10px;
      border-bottom: 1px solid var(--line);
      text-align: right;
      font-size: 0.86rem;
      white-space: nowrap;
    }}

    th:first-child, td:first-child {{
      text-align: left;
    }}

    th {{
      color: var(--muted);
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}

    .positive {{ color: var(--teal-dark); font-weight: 900; }}
    .negative {{ color: #b83229; font-weight: 900; }}

    .callouts {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }}

    .callout {{
      padding: 15px;
      border-radius: var(--radius);
      border: 1px solid var(--line);
      background: white;
    }}

    .callout strong {{
      display: block;
      margin-bottom: 8px;
    }}

    .callout p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.5;
      font-size: 0.9rem;
    }}

    .quality-list {{
      display: grid;
      gap: 10px;
    }}

    .quality-item {{
      display: grid;
      grid-template-columns: 96px 1fr;
      gap: 12px;
      align-items: center;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: white;
    }}

    .quality-count {{
      font-weight: 900;
      font-size: 1.15rem;
    }}

    .quality-item p {{
      margin: 3px 0 0;
      color: var(--muted);
      font-size: 0.86rem;
      line-height: 1.45;
    }}

    @media (max-width: 1120px) {{
      .layout {{ grid-template-columns: 1fr; }}
      .sidebar {{
        position: static;
        height: auto;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }}
      .side-note {{ display: none; }}
      .hero, .grid-2 {{ grid-template-columns: 1fr; }}
      .metric-grid, .callouts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}

    @media (max-width: 680px) {{
      main {{ padding: 18px; }}
      .hero h2 {{ font-size: 1.65rem; }}
      .metric-grid, .callouts {{ grid-template-columns: 1fr; }}
      .nav {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
  </style>
</head>
<body>
  <div class="layout">
    <aside class="sidebar">
      <div class="brand">
        <div class="mark">MR</div>
        <div>
          <h1>Model Review Studio</h1>
          <p>Commercial auto liability | Justin Yu</p>
        </div>
      </div>
      <nav class="nav" aria-label="Dashboard sections">
        <a href="#decision">Decision</a>
        <a href="#metrics">Metrics</a>
        <a href="#calibration">Calibration</a>
        <a href="#segments">Segments</a>
        <a href="#quality">Data quality</a>
        <a href="#methodology">Methodology</a>
      </nav>
      <div class="side-note">
        Self-contained review utility for comparing model output files with observed loss results.
      </div>
    </aside>

    <main>
      <section class="hero" id="decision">
        <div>
          <p class="eyebrow">Commercial auto liability model review</p>
          <h2>Evaluate two liability loss models with accuracy, calibration, segmentation, and review controls.</h2>
          <p>This dashboard compares the model with the interaction feature against the model without it. The analysis favors the interaction model on predictive error while calling out tail behavior and upstream data quality questions.</p>
        </div>
        <aside class="decision-card">
          <span>Recommendation</span>
          <strong>Proceed with the interaction model for deeper review</strong>
          <p>It reduces MAE from {without_metrics['mae']:,.0f} to {with_metrics['mae']:,.0f} and RMSE from {without_metrics['rmse']:,.0f} to {with_metrics['rmse']:,.0f}, with similar aggregate bias.</p>
        </aside>
      </section>

      <section class="metric-grid" id="metrics">
        {card_html}
      </section>

      <section class="grid-2">
        <article class="panel">
          <div class="panel-header">
            <div>
              <span class="panel-label">Model comparison</span>
              <h3>Error and portfolio bias</h3>
              <p class="panel-copy">Lower is better for MAE, RMSE, WAPE, and absolute bias.</p>
            </div>
            <div class="legend">
              <span><i style="background:#007f79"></i>With interaction</span>
              <span><i style="background:#ff6b5f"></i>Without interaction</span>
            </div>
          </div>
          <svg class="chart" id="metricChart" role="img" aria-label="Metric comparison chart"></svg>
        </article>

        <article class="panel" id="calibration">
          <div class="panel-header">
            <div>
              <span class="panel-label">Calibration</span>
              <h3>Predicted vs observed by risk decile</h3>
              <p class="panel-copy">Each model is sorted into deciles by its own prediction.</p>
            </div>
            <div class="legend">
              <span><i style="background:#151716"></i>Actual</span>
              <span><i style="background:#007f79"></i>With</span>
              <span><i style="background:#ff6b5f"></i>Without</span>
            </div>
          </div>
          <svg class="chart" id="calibrationChart" role="img" aria-label="Calibration chart"></svg>
        </article>
      </section>

      <section class="grid-2">
        <article class="panel">
          <div class="panel-header">
            <div>
              <span class="panel-label">Lift</span>
              <h3>Loss captured by highest predicted risk</h3>
              <p class="panel-copy">A stronger model captures more observed loss in the first population buckets.</p>
            </div>
            <div class="legend">
              <span><i style="background:#007f79"></i>With interaction</span>
              <span><i style="background:#ff6b5f"></i>Without interaction</span>
              <span><i style="background:#a8b4af"></i>Baseline</span>
            </div>
          </div>
          <svg class="chart" id="liftChart" role="img" aria-label="Lift chart"></svg>
        </article>

        <article class="panel">
          <div class="panel-header">
            <div>
              <span class="panel-label">Review findings</span>
              <h3>Key interpretation</h3>
            </div>
          </div>
          <div class="callouts">
            <div class="callout">
              <strong>1. Primary result</strong>
              <p>The interaction model is the better starting point because it materially lowers point-level error while keeping portfolio bias close to the non-interaction model.</p>
            </div>
            <div class="callout">
              <strong>2. Main caution</strong>
              <p>The interaction model has a much higher maximum prediction, so tail drivers, capping strategy, and reasonableness should be reviewed before production use.</p>
            </div>
            <div class="callout">
              <strong>3. Reusable design</strong>
              <p>The tool separates data loading, metric calculation, segmentation, and presentation so future model-output reviews can use the same workflow.</p>
            </div>
          </div>
        </article>
      </section>

      <section class="panel" id="segments">
        <div class="panel-header">
          <div>
            <span class="panel-label">Segment review</span>
            <h3>Where the interaction model helps or hurts</h3>
            <p class="panel-copy">Positive RMSE improvement means the interaction model has lower RMSE than the model without the interaction.</p>
          </div>
          <div class="controls">
            <label for="segmentSelect" class="panel-label">Feature</label>
            <select id="segmentSelect"></select>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Segment</th>
                <th>Rows</th>
                <th>Avg actual</th>
                <th>RMSE with</th>
                <th>RMSE without</th>
                <th>RMSE improvement</th>
                <th>Bias with</th>
                <th>Bias without</th>
              </tr>
            </thead>
            <tbody id="segmentTable"></tbody>
          </table>
        </div>
      </section>

      <section class="grid-2" id="quality">
        <article class="panel">
          <div class="panel-header">
            <div>
              <span class="panel-label">Data quality</span>
              <h3>Automated checks</h3>
              <p class="panel-copy">These are not necessarily blockers, but they are important review questions before relying on the output.</p>
            </div>
          </div>
          <div class="quality-list" id="qualityList"></div>
        </article>

        <article class="panel">
          <div class="panel-header">
            <div>
              <span class="panel-label">Model disagreement</span>
              <h3>Largest prediction gaps</h3>
              <p class="panel-copy">The largest differences are useful for targeted reasonableness review and explaining the interaction effect.</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Driver</th>
                  <th>Vehicle</th>
                  <th>Interaction</th>
                  <th>Loss</th>
                  <th>With</th>
                  <th>Without</th>
                  <th>Delta</th>
                </tr>
              </thead>
              <tbody id="disagreementTable"></tbody>
            </table>
          </div>
        </article>
      </section>

      <section class="panel" id="methodology">
        <div class="panel-header">
          <div>
            <span class="panel-label">Methodology</span>
            <h3>Review workflow</h3>
            <p class="panel-copy">The dashboard is generated from the provided CSV using a repeatable workflow that can be adapted to similar model-output reviews.</p>
          </div>
        </div>
        <div class="callouts">
          <div class="callout">
            <strong>1. Validate inputs</strong>
            <p>Load the required fields, confirm numeric values, and flag records that conflict with the stated field definitions.</p>
          </div>
          <div class="callout">
            <strong>2. Compare models</strong>
            <p>Evaluate error, aggregate bias, calibration, lift, and segment performance for both prediction columns.</p>
          </div>
          <div class="callout">
            <strong>3. Identify review items</strong>
            <p>Highlight tail behavior, data quality flags, and segments where model performance materially differs.</p>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const REVIEW = {data_json};
    const fmtMoney = new Intl.NumberFormat("en-US", {{ style: "currency", currency: "USD", maximumFractionDigits: 0 }});
    const fmtNum = new Intl.NumberFormat("en-US", {{ maximumFractionDigits: 0 }});
    const fmtPct = new Intl.NumberFormat("en-US", {{ style: "percent", maximumFractionDigits: 1 }});

    function svg(tag, attrs = {{}}, children = []) {{
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
      children.forEach((child) => node.appendChild(child));
      return node;
    }}

    function clear(node) {{
      while (node.firstChild) node.removeChild(node.firstChild);
    }}

    function scale(value, domainMin, domainMax, rangeMin, rangeMax) {{
      if (domainMax === domainMin) return rangeMin;
      return rangeMin + ((value - domainMin) / (domainMax - domainMin)) * (rangeMax - rangeMin);
    }}

    function addText(root, text, x, y, attrs = {{}}) {{
      root.appendChild(svg("text", {{ x, y, fill: "#65706d", "font-size": "11", "font-weight": "800", ...attrs }}, [document.createTextNode(text)]));
    }}

    function linePath(points) {{
      return points.map((point, index) => `${{index === 0 ? "M" : "L"}} ${{point.x}} ${{point.y}}`).join(" ");
    }}

    function renderMetricChart() {{
      const root = document.getElementById("metricChart");
      clear(root);
      const width = root.clientWidth || 720;
      const height = root.clientHeight || 310;
      root.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);

      const margin = {{ top: 18, right: 20, bottom: 50, left: 58 }};
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const metrics = [
        ["MAE", REVIEW.metrics.with_interaction.mae, REVIEW.metrics.without_interaction.mae],
        ["RMSE", REVIEW.metrics.with_interaction.rmse, REVIEW.metrics.without_interaction.rmse],
        ["WAPE", REVIEW.metrics.with_interaction.wape * 1000, REVIEW.metrics.without_interaction.wape * 1000],
        ["Abs bias", Math.abs(REVIEW.metrics.with_interaction.bias_pct) * 10000, Math.abs(REVIEW.metrics.without_interaction.bias_pct) * 10000],
      ];
      const maxValue = Math.max(...metrics.flatMap((item) => [item[1], item[2]])) * 1.12;
      const groupW = plotW / metrics.length;
      const barW = Math.min(42, groupW / 4);

      root.appendChild(svg("line", {{ x1: margin.left, y1: margin.top + plotH, x2: width - margin.right, y2: margin.top + plotH, stroke: "#dfe8e4" }}));

      metrics.forEach((item, index) => {{
        const cx = margin.left + index * groupW + groupW / 2;
        const withH = scale(item[1], 0, maxValue, 0, plotH);
        const withoutH = scale(item[2], 0, maxValue, 0, plotH);
        root.appendChild(svg("rect", {{ x: cx - barW - 3, y: margin.top + plotH - withH, width: barW, height: withH, rx: 5, fill: "#007f79" }}));
        root.appendChild(svg("rect", {{ x: cx + 3, y: margin.top + plotH - withoutH, width: barW, height: withoutH, rx: 5, fill: "#ff6b5f" }}));
        addText(root, item[0], cx, height - 18, {{ "text-anchor": "middle" }});
      }});

      addText(root, "scaled for comparison", margin.left, 18, {{ fill: "#65706d" }});
    }}

    function renderCalibrationChart() {{
      const root = document.getElementById("calibrationChart");
      clear(root);
      const width = root.clientWidth || 720;
      const height = root.clientHeight || 310;
      root.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);

      const margin = {{ top: 18, right: 22, bottom: 42, left: 58 }};
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      const rows = REVIEW.calibration.with_interaction;
      const maxValue = Math.max(
        ...rows.map((row) => row.avg_actual),
        ...REVIEW.calibration.with_interaction.map((row) => row.avg_predicted),
        ...REVIEW.calibration.without_interaction.map((row) => row.avg_predicted)
      ) * 1.08;

      drawAxes(root, width, height, margin);
      const series = [
        {{ values: rows.map((row) => row.avg_actual), color: "#151716", width: 3 }},
        {{ values: REVIEW.calibration.with_interaction.map((row) => row.avg_predicted), color: "#007f79", width: 3 }},
        {{ values: REVIEW.calibration.without_interaction.map((row) => row.avg_predicted), color: "#ff6b5f", width: 3 }},
      ];

      series.forEach((item) => {{
        const points = item.values.map((value, index) => ({{
          x: scale(index + 1, 1, 10, margin.left, margin.left + plotW),
          y: scale(value, 0, maxValue, margin.top + plotH, margin.top),
        }}));
        root.appendChild(svg("path", {{ d: linePath(points), fill: "none", stroke: item.color, "stroke-width": item.width, "stroke-linecap": "round", "stroke-linejoin": "round" }}));
        points.forEach((point) => root.appendChild(svg("circle", {{ cx: point.x, cy: point.y, r: 3.5, fill: item.color }})));
      }});

      [1, 5, 10].forEach((value) => addText(root, String(value), scale(value, 1, 10, margin.left, margin.left + plotW), height - 18, {{ "text-anchor": "middle" }}));
      addText(root, "Risk decile", width / 2, height - 2, {{ "text-anchor": "middle" }});
      addText(root, fmtMoney.format(maxValue), 8, margin.top + 8);
    }}

    function renderLiftChart() {{
      const root = document.getElementById("liftChart");
      clear(root);
      const width = root.clientWidth || 720;
      const height = root.clientHeight || 310;
      root.setAttribute("viewBox", `0 0 ${{width}} ${{height}}`);
      const margin = {{ top: 18, right: 22, bottom: 42, left: 58 }};
      const plotW = width - margin.left - margin.right;
      const plotH = height - margin.top - margin.bottom;
      drawAxes(root, width, height, margin);

      const draw = (rows, color, key) => {{
        const points = rows.map((row) => ({{
          x: scale(row.population_pct, 0.1, 1, margin.left, margin.left + plotW),
          y: scale(row[key], 0, 1, margin.top + plotH, margin.top),
        }}));
        root.appendChild(svg("path", {{ d: linePath(points), fill: "none", stroke: color, "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round" }}));
      }};

      draw(REVIEW.lift.with_interaction, "#007f79", "captured_loss_pct");
      draw(REVIEW.lift.without_interaction, "#ff6b5f", "captured_loss_pct");
      draw(REVIEW.lift.with_interaction, "#a8b4af", "baseline_pct");
      [0.1, 0.5, 1].forEach((value) => addText(root, fmtPct.format(value), scale(value, 0.1, 1, margin.left, margin.left + plotW), height - 18, {{ "text-anchor": "middle" }}));
      addText(root, "Population sorted by predicted risk", width / 2, height - 2, {{ "text-anchor": "middle" }});
      addText(root, "100%", 18, margin.top + 8);
    }}

    function drawAxes(root, width, height, margin) {{
      const plotH = height - margin.top - margin.bottom;
      root.appendChild(svg("line", {{ x1: margin.left, y1: margin.top, x2: margin.left, y2: margin.top + plotH, stroke: "#dfe8e4" }}));
      root.appendChild(svg("line", {{ x1: margin.left, y1: margin.top + plotH, x2: width - margin.right, y2: margin.top + plotH, stroke: "#dfe8e4" }}));
      for (let i = 1; i < 4; i += 1) {{
        const y = margin.top + (plotH / 4) * i;
        root.appendChild(svg("line", {{ x1: margin.left, y1: y, x2: width - margin.right, y2: y, stroke: "#edf1ef", "stroke-dasharray": "4 5" }}));
      }}
    }}

    function renderSegmentControls() {{
      const select = document.getElementById("segmentSelect");
      select.innerHTML = Object.entries(REVIEW.segment_labels)
        .map(([key, label]) => `<option value="${{key}}">${{label}}</option>`)
        .join("");
      select.addEventListener("change", () => renderSegmentTable(select.value));
      renderSegmentTable(select.value || Object.keys(REVIEW.segment_labels)[0]);
    }}

    function renderSegmentTable(feature) {{
      const rows = REVIEW.segments[feature] || [];
      document.getElementById("segmentTable").innerHTML = rows.map((row) => {{
        const improvementClass = row.rmse_improvement >= 0 ? "positive" : "negative";
        return `
          <tr>
            <td>${{row.segment}}</td>
            <td>${{fmtNum.format(row.count)}}</td>
            <td>${{fmtMoney.format(row.avg_actual)}}</td>
            <td>${{fmtMoney.format(row.rmse_with)}}</td>
            <td>${{fmtMoney.format(row.rmse_without)}}</td>
            <td class="${{improvementClass}}">${{fmtMoney.format(row.rmse_improvement)}}</td>
            <td>${{fmtPct.format(row.bias_with)}}</td>
            <td>${{fmtPct.format(row.bias_without)}}</td>
          </tr>
        `;
      }}).join("");
    }}

    function renderQuality() {{
      document.getElementById("qualityList").innerHTML = REVIEW.quality.map((item) => `
        <div class="quality-item">
          <div class="quality-count">${{fmtNum.format(item.count)}}</div>
          <div>
            <strong>${{item.label}}</strong>
            <p>${{item.note}}</p>
          </div>
        </div>
      `).join("");
    }}

    function renderDisagreements() {{
      document.getElementById("disagreementTable").innerHTML = REVIEW.disagreements.slice(0, 12).map((row) => `
        <tr>
          <td>${{row.driver_age.toFixed(0)}}</td>
          <td>${{row.vehicle_age.toFixed(1)}}</td>
          <td>${{row.age_x_vehicle_age.toFixed(1)}}</td>
          <td>${{fmtMoney.format(row.loss)}}</td>
          <td>${{fmtMoney.format(row.with_interaction)}}</td>
          <td>${{fmtMoney.format(row.without_interaction)}}</td>
          <td class="${{row.difference >= 0 ? "positive" : "negative"}}">${{fmtMoney.format(row.difference)}}</td>
        </tr>
      `).join("");
    }}

    function renderAll() {{
      renderMetricChart();
      renderCalibrationChart();
      renderLiftChart();
      renderSegmentControls();
      renderQuality();
      renderDisagreements();
    }}

    window.addEventListener("resize", () => {{
      renderMetricChart();
      renderCalibrationChart();
      renderLiftChart();
    }});
    renderAll();
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = load_rows(input_path)
    review = make_review(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_dashboard(review), encoding="utf-8")
    print(f"Generated {output_path} from {len(rows):,} rows.")


if __name__ == "__main__":
    main()
