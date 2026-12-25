from pathlib import Path
import json
import shutil
import subprocess
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import xgboost as xgb


TARGET = "net_revenue_usd"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "ecommerce_modeling_prepared.csv"
RAW_PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed" / "ecommerce_processed.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

POST_ORDER_FEATURES = {
    "rating",
    "delivery_days",
    "delivery_speed",
    "shipping_method",
    "shipping_cost_usd",
}


def load_data():
    data = pd.read_csv(DATA_PATH)
    dates = pd.read_csv(RAW_PROCESSED_PATH, usecols=["order_date"])
    dates["order_date"] = pd.to_datetime(dates["order_date"], errors="raise")
    if len(data) != len(dates):
        raise ValueError("Date and modeling rows do not align.")

    data["order_date"] = dates["order_date"]
    feature_columns = [
        column for column in data.columns
        if column not in {TARGET, "order_date"} and column not in POST_ORDER_FEATURES
    ]
    return data, feature_columns


def make_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residual = y_true - y_pred
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)),
        "underprediction_count": int(np.sum(residual > 0)),
        "mean_residual": float(np.mean(residual)),
    }


def revenue_bucket_metrics(y_true, y_pred):
    frame = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    frame["bucket"] = pd.cut(
        frame["actual"],
        bins=[-np.inf, 100, 300, 600, 1000, np.inf],
        labels=["<=$100", "$101-$300", "$301-$600", "$601-$1000", ">$1000"],
    )
    result = {}
    for bucket, group in frame.groupby("bucket", observed=True):
        result[str(bucket)] = {
            "rows": len(group),
            "MAE": float(mean_absolute_error(group["actual"], group["predicted"])),
            "mean_actual": float(group["actual"].mean()),
        }
    return result


def rolling_windows(data):
    starts = pd.to_datetime([
        "2025-07-01",
        "2025-09-01",
        "2025-11-01",
    ])
    for index, test_start in enumerate(starts):
        test_end = test_start + pd.offsets.MonthBegin(2)
        train = data["order_date"].lt(test_start)
        test = data["order_date"].ge(test_start) & data["order_date"].lt(test_end)
        if train.sum() == 0 or test.sum() == 0:
            continue
        yield index + 1, train, test


def train_fold(X_train, y_train, X_test, y_test, model_name):
    if model_name == "Mean baseline":
        prediction = np.full(len(y_test), y_train.mean())
        return prediction, None

    if model_name == "Ridge regression":
        preprocessor = make_preprocessor(X_train)
        X_train_encoded = preprocessor.fit_transform(X_train)
        X_test_encoded = preprocessor.transform(X_test)
        model = Ridge(alpha=10.0, solver="lsqr")
        model.fit(X_train_encoded, y_train)
        return model.predict(X_test_encoded), (model, preprocessor)

    if model_name == "HistGradientBoosting":
        categorical = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        numeric = X_train.select_dtypes(include="number").columns.tolist()
        preprocessor = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             categorical),
        ])
        X_train_encoded = preprocessor.fit_transform(X_train)
        X_test_encoded = preprocessor.transform(X_test)
        model = HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        )
        model.fit(X_train_encoded, y_train)
        return model.predict(X_test_encoded), (model, preprocessor)

    if model_name == "XGBoost":
        preprocessor = make_preprocessor(X_train)
        X_train_encoded = preprocessor.fit_transform(X_train)
        X_test_encoded = preprocessor.transform(X_test)
        gpu_available = shutil.which("nvidia-smi") is not None
        if gpu_available:
            gpu_available = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
            ).returncode == 0
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            device="cuda" if gpu_available else "cpu",
        )
        model.fit(X_train_encoded, y_train, verbose=False)
        return model.predict(X_test_encoded), (model, preprocessor)

    raise ValueError(f"Unknown model: {model_name}")


def main():
    data, feature_columns = load_data()
    model_names = [
        "Mean baseline",
        "Ridge regression",
        "HistGradientBoosting",
        "XGBoost",
    ]
    benchmark = {}
    saved_artifact = None

    for fold, train_mask, test_mask in rolling_windows(data):
        X_train = data.loc[train_mask, feature_columns]
        X_test = data.loc[test_mask, feature_columns]
        y_train = data.loc[train_mask, TARGET]
        y_test = data.loc[test_mask, TARGET]
        print(f"Fold {fold}: {len(X_train):,} train, {len(X_test):,} test")

        fold_results = {}
        for model_name in model_names:
            start = time.perf_counter()
            prediction, artifact = train_fold(
                X_train, y_train, X_test, y_test, model_name
            )
            elapsed = time.perf_counter() - start
            fold_results[model_name] = {
                **metrics(y_test, prediction),
                "fit_seconds": round(elapsed, 2),
            }
            if model_name == "XGBoost":
                saved_artifact = artifact
                fold_results[model_name]["revenue_buckets"] = revenue_bucket_metrics(
                    y_test, prediction
                )
            print(f"  {model_name}: MAE={fold_results[model_name]['MAE']:,.2f}")
        benchmark[f"fold_{fold}"] = fold_results

    aggregate = {}
    for model_name in model_names:
        maes = [benchmark[fold][model_name]["MAE"] for fold in benchmark]
        r2s = [benchmark[fold][model_name]["R2"] for fold in benchmark]
        rmses = [benchmark[fold][model_name]["RMSE"] for fold in benchmark]
        aggregate[model_name] = {
            "mean_MAE": float(np.mean(maes)),
            "mean_RMSE": float(np.mean(rmses)),
            "mean_R2": float(np.mean(r2s)),
        }

    results = {
        "validation": "rolling-origin chronological backtest",
        "target": TARGET,
        "excluded_features": sorted(POST_ORDER_FEATURES),
        "feature_count": len(feature_columns),
        "folds": benchmark,
        "aggregate": aggregate,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "advanced_model_benchmark.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if saved_artifact is not None:
        model, preprocessor = saved_artifact
        joblib.dump({
            "model": model,
            "preprocessor": preprocessor,
            "model_name": "XGBoost rolling benchmark",
            "target": TARGET,
            "features": feature_columns,
            "validation": "rolling-origin chronological backtest",
            "metrics": aggregate,
        }, MODEL_DIR / "xgboost_rolling_net_revenue.joblib")

    print(json.dumps(results["aggregate"], indent=2))
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
