import os
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import yaml

# Настройка стиля
sns.set_style("whitegrid")

def main():
    # Находим текущую папку (src), поднимаемся на уровень выше (lab-02-regression)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Путь к конфигу
    config_path = os.path.join(base_dir, "configs", "baseline.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Путь к данным (из первой лабы)
    data_path = os.path.join(base_dir, "..", "lab-01-eda", "notebooks", "Fish.csv")
    df = pd.read_csv(data_path)
    
    # Разбиение
    species_col = cfg["categorical_features"][0]
    train_val, test = train_test_split(
        df, test_size=cfg["test_size"], stratify=df[species_col], random_state=cfg["random_state"])
    train_test_split(
        train_val, test_size=cfg["val_size"], stratify=train_val[species_col], random_state=cfg["random_state"])

    # 2. Загружаем модель
    run_id = "3bdf00bb227c46f6912cde1be11b5242" # ID модели E4
    print(f"Загружаем модель: {run_id}...")
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    # 3. Делаем прогноз
    test = test.copy()
    test["V_approx"] = test["Length3"] * test["Height"] * test["Width"]
    features = cfg["numeric_features"] + ["V_approx"] + cfg["categorical_features"]
    
    test["pred"] = model.predict(test[features])
    test["residual"] = test["Weight"] - test["pred"]
    test["abs_error"] = test["residual"].abs()

    # Создаем папку для графиков
    figures_dir = os.path.join(base_dir, "reports", "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # 4. График Истина vs Прогноз
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=test["Weight"], y=test["pred"], hue=test["Species"], alpha=0.8)
    plt.plot([test["Weight"].min(), test["Weight"].max()], [test["Weight"].min(), test["Weight"].max()], 'r--', lw=2)
    plt.title("Истинная масса vs Предсказанная (Тест)")
    plt.xlabel("Истинная масса (г)")
    plt.ylabel("Предсказанная масса (г)")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "04_pred_vs_true.png"), dpi=120)
    plt.close()

    # 5. График Остатков
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=test["pred"], y=test["residual"], hue=test["Species"], alpha=0.8)
    plt.axhline(0, color='red', linestyle='--')
    plt.title("График остатков (Ошибки модели)")
    plt.xlabel("Предсказанная масса (г)")
    plt.ylabel("Остаток (Истина - Прогноз, г)")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "05_residuals.png"), dpi=120)
    plt.close()

    # 6. MAE по размерным группам
    print("\n=== MAE по размерным группам (Weight) ===")
    test["size_group"] = pd.cut(test["Weight"], 
                                bins=[0, 300, 800, 2000], 
                                labels=["Мелкие (<300г)", "Средние (300-800г)", "Крупные (>800г)"])
    
    mae_by_size = test.groupby("size_group")["abs_error"].mean()
    print(mae_by_size.round(1))

if __name__ == "__main__":
    main()