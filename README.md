# Ecommerce EDA and Sales Prediction

<div align="center">

**An end-to-end analysis of 1M+ e-commerce transactions, from data preparation and business insights to time-aware revenue modeling.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1F6FB2)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

</div>

## Overview

This project examines transactional, customer, product, pricing, marketing, and fulfillment data to answer practical e-commerce questions and estimate net revenue.

The analysis combines:

- structured data cleaning and exploratory analysis;
- category, customer, geography, discount, operational, and risk insights;
- leakage-aware feature preparation;
- baseline and machine-learning model comparisons;
- chronological validation that measures performance on later periods.

The dataset contains **1,000,123 transactions** spanning **February 2024 to February 2026**. It is used for portfolio analysis and is not presented as evidence from a real company.

---

## Business Questions

- Which customer segments and product categories contribute the most sales?
- How do discounts affect revenue and profitability?
- Which markets provide the strongest commercial performance?
- How does fulfillment affect the customer experience and margins?
- Which transaction patterns indicate elevated fraud risk?
- How accurately can net revenue be estimated from pre-outcome information?

---

## Project Structure

| Stage | Notebook | Purpose |
|---|---|---|
| 01 | `01_Data_Understanding.ipynb` | Review schema, data quality, distributions, and initial hypotheses |
| 02 | `02_Data_Cleaning.ipynb` | Handle missing values, types, duplicates, and inconsistent fields |
| 03 | `03_Exploratory_Data_Analysis.ipynb` | Examine univariate, bivariate, and correlation patterns |
| 04 | `04_Feature_Engineer.ipynb` | Create business-oriented features and segments |
| 05 | `05_Sales_Analysis.ipynb` | Analyze revenue, profit, categories, markets, discounts, and seasonality |
| 06 | `06_Customer_Analysis.ipynb` | Evaluate customer segments, loyalty, engagement, and repeat behavior |
| 07 | `07_Operational_Fulfillment_Analysis.ipynb` | Assess delivery, shipping, returns, and fulfillment performance |
| 08 | `08_Risk_Transaction_Analyis.ipynb` | Analyze fraud-risk scores and transaction characteristics |
| 09 | `09_Model_Preparation.ipynb` | Define the target, select predictors, and control target leakage |
| 10 | `10_Model_Training.ipynb` | Compare baseline, linear, and boosted regression experiments |
| 11 | `11_Model_Evaluation.ipynb` | Evaluate held-out performance and residual behavior |

Supporting files:

```text
dataset/
  raw/        Source data
  cleaned/    Cleaned transaction data
  processed/  Modeling and analysis-ready data

models/
  Saved trained model artifacts

reports/
  Validation metrics, benchmark results, and feature-ablation findings

src/
  Reusable chronological evaluation and benchmarking scripts

tests/
  Focused standard-library tests
```

---

## Modeling Approach

The prediction target is `net_revenue_usd`.

Direct target components and derived fields are excluded, including gross revenue, discount amount, profit, profit margin, and order-value segments. Delivery duration, delivery speed, shipping cost, shipping method, and rating are also excluded from the production-style experiments because they may not be available when a revenue estimate is needed.

The benchmark includes:

- mean baseline;
- Ridge regression;
- HistGradientBoosting;
- XGBoost;
- rolling-origin chronological validation;
- revenue-bucket error analysis;
- feature ablation.

The original notebooks use a random 20% held-out test set for an initial benchmark. Reusable scripts provide a stricter chronological check to represent future-period deployment more realistically.

---

## Results

### Random held-out test

The notebook workflow reports the following XGBoost result on 200,025 held-out transactions:

| Metric | Result |
|---|---:|
| MAE | $81.20 |
| RMSE | $131.89 |
| R2 | 0.872 |
| MAPE | 23.81% |

This result is useful for model comparison, but a random split may not represent future deployment.

### Rolling chronological benchmark

Three chronological folds compared mean, Ridge, HistGradientBoosting, and XGBoost models:

| Model | Mean MAE | Mean RMSE | Mean R2 |
|---|---:|---:|---:|
| Mean baseline | $273.19 | $370.31 | approximately 0.000 |
| Ridge regression | $132.83 | $188.99 | 0.740 |
| HistGradientBoosting | $81.52 | $132.46 | 0.872 |
| XGBoost | $81.59 | $132.59 | 0.872 |

HistGradientBoosting was marginally stronger on average, while XGBoost remained practically equivalent. Both non-linear models substantially reduced error relative to Ridge.

### Error and feature analysis

- XGBoost MAE increases with revenue value, from about **$20** for transactions below $100 to about **$261** for transactions above $1,000.
- A Ridge feature-ablation experiment found negligible incremental value from customer, campaign, and operational feature groups.
- The findings support a cautious interpretation: transaction-level pricing and basket characteristics provide the strongest predictive signal, while demographic or marketing features should not be overemphasized.

---

## Key Takeaways

- Non-linear models perform consistently across chronological folds.
- The strongest gain comes from moving beyond a mean or linear baseline.
- A random holdout is not sufficient evidence for future-period performance.
- Absolute error grows as transaction value grows.
- Predictive performance should not be interpreted as proof of causality or commercial impact.

---

## Reproducibility

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the chronological evaluation:

```powershell
python src/time_aware_evaluation.py
```

Run the rolling-origin benchmark:

```powershell
python src/advanced_model_benchmark.py
```

Run the feature-ablation analysis:

```powershell
python src/feature_ablation.py
```

Run the focused tests:

```powershell
python -m unittest discover -s tests -v
```

Open the notebooks in VS Code or Jupyter and run them in numbered order.

---

## Limitations

- The dataset is a portfolio dataset and may not represent a real production e-commerce distribution.
- Historical patterns may differ from future customer behavior or market conditions.
- The project evaluates correlation and prediction, not causal treatment effects.
- Feature availability, retraining frequency, and deployment drift require additional validation in a production system.
- Random and chronological splits answer different questions and should not be reported as equivalent.

---

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Jupyter
