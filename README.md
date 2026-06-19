# Commercial Auto Liability Model Review

Prepared by Justin Yu

This project evaluates two commercial auto liability loss models:

- `predictions_w_interaction`: model with the interaction feature.
- `predictions_wo_interaction`: model without the interaction feature.

The output is a self-contained HTML dashboard that compares accuracy, aggregate bias, calibration, lift, segment performance, data quality, and records where the two models disagree most.

## Quick Start

Run with Python 3. No third-party packages are required.

The project includes the case study CSV at:

```text
data/model_dataset.csv
```

```bash
python3 model_review_tool.py
```

The dashboard will be written to:

```text
outputs/model_review_dashboard.html
```

Open that file in a browser.

## What The Tool Reviews

The dashboard includes:

- Portfolio-level metrics: MAE, RMSE, WAPE, aggregate bias, actual total loss, and predicted total loss.
- Calibration deciles: observed vs predicted loss by model-ranked risk decile.
- Lift curve: share of observed loss captured by the highest predicted-risk records.
- Segment diagnostics: RMSE and bias by driver age, vehicle age, prior loss score, external variable, and interaction feature buckets.
- Data quality checks: age, vehicle age, bounded prior loss score, loss sign, and prediction sign.
- Disagreement examples: records with the largest difference between the two predictions.

## Recommendation

The interaction model is the better starting point for deeper review. It produces materially lower MAE and RMSE than the non-interaction model, while aggregate bias is similar across the two models.

Important review items:

- The interaction model has a much higher maximum prediction, so tail reasonableness should be reviewed.
- The dataset contains data quality issues, including negative vehicle ages and prior loss scores outside the described 0 to 1 range.
- Production approval would require review beyond this initial analysis, including stability checks, monitoring design, and business reasonableness review.

## Design

The code separates the review into four reusable steps:

1. Load and validate the CSV.
2. Compute metrics, deciles, lift, segments, and data quality checks.
3. Embed the resulting review object into a static dashboard.
4. Render the dashboard with browser-native HTML, CSS, SVG, and JavaScript.

This keeps setup light while still showing a path toward a reusable internal model review utility.
