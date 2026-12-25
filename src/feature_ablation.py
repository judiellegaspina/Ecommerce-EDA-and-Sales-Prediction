from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.advanced_model_benchmark import load_data
TARGET = "net_revenue_usd"


def run_ablation(feature_columns, X_train, X_test, y_train, y_test):
    categorical = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = Ridge(alpha=10.0, solver="lsqr")
    model.fit(preprocessor.fit_transform(X_train), y_train)
    prediction = model.predict(preprocessor.transform(X_test))
    return {
        "MAE": float(mean_absolute_error(y_test, prediction)),
        "RMSE": float(mean_squared_error(y_test, prediction) ** 0.5),
        "R2": float(r2_score(y_test, prediction)),
        "feature_count": len(feature_columns),
    }


def main():
    data, feature_columns = load_data()
    test_start = pd.Timestamp("2025-11-01")
    test_end = pd.Timestamp("2026-01-01")
    train_mask = data["order_date"].lt(test_start)
    test_mask = data["order_date"].ge(test_start) & data["order_date"].lt(test_end)

    y_train = data.loc[train_mask, TARGET]
    y_test = data.loc[test_mask, TARGET]
    X = data[feature_columns]
    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    customer = {
        "gender", "age", "age_group", "customer_segment", "customer_name",
        "customer_loyalty_score", "loyalty_tier",
    }
    campaign = {
        "coupon_used", "campaign_source", "traffic_source",
    }
    operational = {
        "payment_method", "shipping_country", "shipment_type",
        "session_duration_min", "pages_visited", "abandoned_cart_before",
        "fraud_risk_score", "fraud_risk_level", "device_type",
    }

    scenarios = {
        "all_features": feature_columns,
        "without_customer": [column for column in feature_columns if column not in customer],
        "without_campaign": [column for column in feature_columns if column not in campaign],
        "without_operational": [column for column in feature_columns if column not in operational],
    }

    results = {}
    for name, columns in scenarios.items():
        results[name] = run_ablation(
            columns,
            X_train[columns],
            X_test[columns],
            y_train,
            y_test,
        )

    output = {
        "validation": "chronological ablation",
        "train_start": str(data.loc[train_mask, "order_date"].min()),
        "train_end": str(data.loc[train_mask, "order_date"].max()),
        "test_start": str(test_start),
        "test_end": str(test_end),
        "test_rows": len(y_test),
        "scenarios": results,
    }

    report_path = PROJECT_ROOT / "reports" / "feature_ablation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
