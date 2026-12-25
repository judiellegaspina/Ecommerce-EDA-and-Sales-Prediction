from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "net_revenue_usd"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA = PROJECT_ROOT / "dataset" / "processed" / "ecommerce_processed.csv"
MODEL_DATA = PROJECT_ROOT / "dataset" / "processed" / "ecommerce_modeling_prepared.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = PROJECT_ROOT / "models" / "time_aware_net_revenue_model.joblib"
METRICS_PATH = OUTPUT_DIR / "time_aware_metrics.json"

POST_ORDER_FEATURES = {
    "rating",
    "delivery_days",
    "delivery_speed",
    "shipping_method",
    "shipping_cost_usd",
}


def chronological_holdout(processed_path=PROCESSED_DATA, model_path=MODEL_DATA,
                          cutoff="2026-01-01"):
    dates = pd.read_csv(processed_path, usecols=["order_date"])
    dates["order_date"] = pd.to_datetime(dates["order_date"], errors="raise")

    model_data = pd.read_csv(model_path)
    if len(dates) != len(model_data):
        raise ValueError("Processed and modeling datasets contain different row counts.")

    cutoff_date = pd.Timestamp(cutoff)
    train_mask = dates["order_date"].lt(cutoff_date)
    test_mask = ~train_mask

    features = [
        column for column in model_data.drop(columns=[TARGET]).columns
        if column not in POST_ORDER_FEATURES
    ]
    X = model_data[features]
    y = model_data[TARGET]
    return X.loc[train_mask.to_numpy()], X.loc[test_mask.to_numpy()], \
        y.loc[train_mask.to_numpy()], y.loc[test_mask.to_numpy()], dates


def regression_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    X_train, X_test, y_train, y_test, dates = chronological_holdout()

    categorical = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    mean_prediction = np.full(len(y_test), y_train.mean())
    ridge = Ridge(alpha=10.0, solver="lsqr")
    ridge.fit(X_train_encoded, y_train)
    ridge_prediction = ridge.predict(X_test_encoded)

    mean_metrics = regression_metrics(y_test, mean_prediction)
    ridge_metrics = regression_metrics(y_test, ridge_prediction)

    cutoff = pd.Timestamp("2026-01-01")
    results = {
        "validation_type": "chronological holdout",
        "cutoff": cutoff.isoformat(),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_date_range": [
            dates.loc[dates["order_date"].lt(cutoff), "order_date"].min().isoformat(),
            dates.loc[dates["order_date"].lt(cutoff), "order_date"].max().isoformat(),
        ],
        "test_date_range": [
            dates.loc[dates["order_date"].ge(cutoff), "order_date"].min().isoformat(),
            dates.loc[dates["order_date"].ge(cutoff), "order_date"].max().isoformat(),
        ],
        "excluded_post_order_features": sorted(POST_ORDER_FEATURES),
        "Mean baseline": mean_metrics,
        "Ridge regression": ridge_metrics,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    joblib.dump({
        "model": ridge,
        "preprocessor": preprocessor,
        "model_name": "Chronological Ridge",
        "target": TARGET,
        "features": X_train.columns.tolist(),
        "metrics": results,
        "validation_type": "chronological holdout",
        "cutoff": cutoff.isoformat(),
    }, MODEL_PATH)

    print(json.dumps(results, indent=2))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
