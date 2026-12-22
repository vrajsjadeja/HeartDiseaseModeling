from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ucimlrepo import fetch_ucirepo

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


@dataclass
class PreparedDataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray


def load_cleveland_data() -> tuple[pd.DataFrame, pd.Series]:
    dataset = fetch_ucirepo(id=45)
    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.iloc[:, 0]

    for col in ("ca", "thal"):
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    y = (pd.to_numeric(y_raw, errors="coerce") > 0).astype(int)
    y.name = "target"
    return X, y


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_week1_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedDataset:
    X, y = load_cleveland_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    return PreparedDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        X_train_transformed=X_train_transformed,
        X_test_transformed=X_test_transformed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1 leakage-free split verification.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prep = prepare_week1_data(test_size=args.test_size, random_state=args.seed)
    print(f"Train: {prep.X_train_transformed.shape} | Test: {prep.X_test_transformed.shape}")
    print(f"Train target rate: {prep.y_train.mean():.3f} | Test target rate: {prep.y_test.mean():.3f}")


if __name__ == "__main__":
    main()
