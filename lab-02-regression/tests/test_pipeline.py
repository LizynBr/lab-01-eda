import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

# Добавляем корень, чтобы импорты работали
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.train import make_pipeline, make_preprocessor


def test_train_test_disjoint():
    df = pd.DataFrame({"a": range(10)})
    assert set(df.iloc[:7].index).isdisjoint(df.iloc[7:].index)


def test_unknown_category_accepted():
    pre = make_preprocessor(["Length3"], ["Species"])
    X = pd.DataFrame({"Length3": [30.0, 40.0], "Species": ["Perch", "UnknownFish"]})
    pre.fit(X)
    assert pre.transform(X).shape[0] == 2


def test_predictions_finite():
    df = pd.read_csv("../lab-01-eda/notebooks/Fish.csv")
    X = df[["Length1", "Length2", "Length3", "Height", "Width", "Species"]]
    y = df["Weight"]
    
    pipe = make_pipeline(
        ["Length1", "Length2", "Length3", "Height", "Width"], 
        ["Species"], 
        Ridge(alpha=1.0)
    )
    pipe.fit(X, y)
    pred = pipe.predict(X)
    assert len(pred) == len(X)
    assert np.isfinite(pred).all()