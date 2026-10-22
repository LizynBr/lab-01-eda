import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

def main(run_id, config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(cfg["data_path"])
    species_col = cfg["categorical_features"][0]

    train_val, test = train_test_split(
        df, test_size=cfg["test_size"],
        stratify=df[species_col], random_state=cfg["random_state"])
    train_test_split(
        train_val, test_size=cfg["val_size"],
        stratify=train_val[species_col], random_state=cfg["random_state"])

    print(f"Загружаем модель: runs:/{run_id}/model")
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    numeric = list(cfg["numeric_features"])
    cat = cfg["categorical_features"]
    
    # Если это E4, добавляем V_approx
    if "V_approx" in str(model.named_steps["preprocess"].transformers_[0][2]):
        test = test.copy()
        test["V_approx"] = test["Length3"] * test["Height"] * test["Width"]
        numeric.append("V_approx")

    X_test = test[numeric + cat]
    y_test = test[cfg["target"]]
    test = test.copy()
    test["pred"] = model.predict(X_test)
    test["abs_error"] = (test["Weight"] - test["pred"]).abs()

    print("\n=== 5 крупнейших абсолютных ошибок ===")
    top5 = test.nlargest(5, "abs_error")[
        ["Species", "Weight", "pred", "abs_error", "Length3", "Height", "Width"]]
    print(top5.to_string(index=False))

    print("\n=== MAE по видам (средняя ошибка в граммах) ===")
    mae_by_species = test.groupby("Species").apply(
        lambda g: mean_absolute_error(g["Weight"], g["pred"]))
    print(mae_by_species.round(1))

    print("\n=== Отрицательные прогнозы ===")
    print("Количество:", int((test["pred"] <= 0).sum()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True, help="ID лучшего запуска")
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    main(args.run_id, args.config)