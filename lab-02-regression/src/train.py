import argparse
import os
import sys
from pathlib import Path

# Чтобы импорты работали корректно
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_data(df, cfg):
    species_col = cfg["categorical_features"][0]
    train_val, test = train_test_split(
        df, test_size=cfg["test_size"],
        stratify=df[species_col], random_state=cfg["random_state"])
    train, val = train_test_split(
        train_val, test_size=cfg["val_size"],
        stratify=train_val[species_col], random_state=cfg["random_state"])
    return train, val, test


def make_preprocessor(numeric_features, categorical_features):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, numeric_features),
        ("cat", categorical, categorical_features),
    ])


def make_pipeline(numeric_features, categorical_features, model):
    return Pipeline([
        ("preprocess", make_preprocessor(numeric_features, categorical_features)),
        ("regressor", model),
    ])


def evaluate(y_true, y_pred):
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cv_scores(pipe, X, y, random_state):
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    neg = cross_val_score(pipe, X, y, cv=kf, scoring="neg_mean_squared_error")
    mse = -neg
    return {"cv_mse_mean": float(mse.mean()), "cv_mse_std": float(mse.std())}


def run_experiment(cfg, train, val, test, name, model, extra_numeric=None):
    train, val, test = train.copy(), val.copy(), test.copy()

    numeric = list(cfg["numeric_features"])
    if extra_numeric:
        for col, formula in extra_numeric.items():
            for d in (train, val, test):
                d[col] = formula(d)
            numeric.append(col)

    cat = cfg["categorical_features"]
    target = cfg["target"]

    X_train, y_train = train[numeric + cat], train[target]
    X_val, y_val = val[numeric + cat], val[target]
    X_test, y_test = test[numeric + cat], test[target]

    pipe = make_pipeline(numeric, cat, model)

    with mlflow.start_run(run_name=name):
        mlflow.log_params({
            "model": type(model).__name__,
            "numeric_features": ",".join(numeric),
            "random_state": cfg["random_state"],
        })

        mlflow.log_metrics(cv_scores(pipe, X_train, y_train, cfg["random_state"]))

        pipe.fit(X_train, y_train)
        val_metrics = evaluate(y_val, pipe.predict(X_val))
        test_metrics = evaluate(y_test, pipe.predict(X_test))
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        pred_df = pd.DataFrame({
            "y_true": y_test.values,
            "y_pred": pipe.predict(X_test),
        })
        pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]
        pred_df.to_csv("test_predictions.csv", index=False)
        mlflow.log_artifact("test_predictions.csv")
        Path("test_predictions.csv").unlink()

        mlflow.sklearn.log_model(
            pipe, 
            artifact_path="model", 
            skops_trusted_types=[
                "numpy.dtype", 
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
            ]
        )

        print(f"[{name}] val={val_metrics}")
        print(f"[{name}] test={test_metrics}")


def main(config_path):
    cfg = load_config(config_path)
    df = pd.read_csv(cfg["data_path"])
    train, val, test = split_data(df, cfg)
    mlflow.set_experiment(cfg["experiment_name"])

    # E0 — среднее
    run_experiment(cfg, train, val, test, "E0-mean", DummyRegressor(strategy="mean"))
    # E1 — линейная
    run_experiment(cfg, train, val, test, "E1-linear", LinearRegression())
    # E2 — Ridge
    run_experiment(cfg, train, val, test, "E2-ridge", Ridge(alpha=1.0))
    # E3 — бустинг
    run_experiment(cfg, train, val, test, "E3-histgb",
                   HistGradientBoostingRegressor(
                       max_depth=4, learning_rate=0.1,
                       max_iter=300, random_state=cfg["random_state"]))
    # E4 — Ridge + V_approx
    run_experiment(
        cfg, train, val, test, "E4-ridge-volume",
        Ridge(alpha=1.0),
        extra_numeric={"V_approx": lambda d: d["Length3"] * d["Height"] * d["Width"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    main(args.config)