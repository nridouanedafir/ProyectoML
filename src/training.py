"""Division de datos, comparacion de modelos y ajuste con validacion cruzada."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_processing import PROCESSED_FILE, ROOT, TARGET


RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_DIR = ROOT / "models"
TRAIN_FILE = ROOT / "data" / "train" / "train.csv"
TEST_FILE = ROOT / "data" / "test" / "test.csv"


def _build_pipeline(data: pd.DataFrame) -> Pipeline:
    features = data.drop(columns=[TARGET])
    numeric_features = features.select_dtypes(include=np.number).columns.tolist()
    categorical_features = features.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", DummyClassifier(strategy="prior")),
        ]
    )


def _model_grids() -> list[dict[str, list[object]]]:
    balanced = {"class_weight": "balanced", "random_state": RANDOM_STATE}
    return [
        {"classifier": [DummyClassifier(strategy="prior")]},
        {
            "classifier": [LogisticRegression(max_iter=1_000, class_weight="balanced")],
            "classifier__C": [0.1, 1.0],
        },
        {
            "classifier": [DecisionTreeClassifier(**balanced, min_samples_leaf=10)],
            "classifier__max_depth": [5, None],
        },
        {
            "classifier": [
                RandomForestClassifier(
                    **balanced, n_estimators=60, min_samples_leaf=5, n_jobs=-1
                )
            ],
            "classifier__max_depth": [10, None],
        },
        {
            "classifier": [
                ExtraTreesClassifier(
                    **balanced, n_estimators=60, min_samples_leaf=5, n_jobs=-1
                )
            ],
            "classifier__max_depth": [10, None],
        },
        {
            "classifier": [
                HistGradientBoostingClassifier(
                    random_state=RANDOM_STATE, l2_regularization=1.0
                )
            ],
            "classifier__max_leaf_nodes": [15, 31],
        },
    ]


def train_models() -> tuple[Path, pd.DataFrame]:
    """Entrena cinco modelos, ajusta hiperparametros y guarda el mejor pipeline."""
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"No existe {PROCESSED_FILE}. Ejecuta primero src/data_processing.py."
        )
    data = pd.read_csv(PROCESSED_FILE)
    if TARGET not in data.columns or data[TARGET].nunique() != 2:
        raise ValueError(f"El dataset procesado debe tener una variable binaria {TARGET!r}.")

    train, test = train_test_split(
        data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET],
    )
    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    x_train = train.drop(columns=[TARGET])
    y_train = train[TARGET].astype(int)
    pipeline = _build_pipeline(train)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=_model_grids(),
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(x_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    candidate_rows: list[dict[str, object]] = []
    for params, mean_score, std_score, rank in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"],
        search.cv_results_["rank_test_score"],
    ):
        model = params["classifier"]
        candidate_rows.append(
            {
                "model": model.__class__.__name__,
                "mean_cv_average_precision": mean_score,
                "std_cv_average_precision": std_score,
                "rank": rank,
                "parameters": json.dumps(
                    {
                        key.removeprefix("classifier__"): value
                        for key, value in params.items()
                        if key.startswith("classifier__")
                    },
                    default=str,
                    sort_keys=True,
                ),
            }
        )
    grid_results = pd.DataFrame(candidate_rows).sort_values("rank")
    grid_results.to_csv(MODEL_DIR / "grid_search_results.csv", index=False)

    model_rows: list[dict[str, object]] = []
    for model_name, group in grid_results.groupby("model", sort=False):
        if model_name == "DummyClassifier":
            continue
        top = group.loc[group["mean_cv_average_precision"].idxmax()]
        chosen = next(
            params
            for params in search.cv_results_["params"]
            if params["classifier"].__class__.__name__ == model_name
            and json.dumps(
                {
                    key.removeprefix("classifier__"): value
                    for key, value in params.items()
                    if key.startswith("classifier__")
                },
                default=str,
                sort_keys=True,
            )
            == top["parameters"]
        )
        if model_name == search.best_estimator_.named_steps["classifier"].__class__.__name__:
            fitted_model = search.best_estimator_
        else:
            fitted_model = _build_pipeline(train).set_params(**chosen)
            fitted_model.fit(x_train, y_train)
        slug = re.sub(r"(?<!^)(?=[A-Z])", "_", model_name).lower()
        joblib.dump(fitted_model, MODEL_DIR / f"trained_model_{slug}.joblib")
        model_rows.append(
            {
                "model": model_name,
                "cv_average_precision": float(top["mean_cv_average_precision"]),
                "cv_std": float(top["std_cv_average_precision"]),
                "parameters": top["parameters"],
            }
        )

    model_comparison = pd.DataFrame(model_rows).sort_values(
        "cv_average_precision", ascending=False
    )
    model_comparison.to_csv(MODEL_DIR / "model_comparison.csv", index=False)
    final_path = MODEL_DIR / "final_model.joblib"
    joblib.dump(search.best_estimator_, final_path)

    summary = {
        "best_model": search.best_estimator_.named_steps["classifier"].__class__.__name__,
        "best_cv_average_precision": float(search.best_score_),
        "best_parameters": {
            key: str(value) for key, value in search.best_params_.items()
        },
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cross_validation_folds": cv.n_splits,
        "training_rows": len(train),
        "test_rows": len(test),
    }
    (MODEL_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Entrenamiento: {len(train):,} filas; prueba reservada: {len(test):,} filas.")
    print(f"Mejor modelo (CV average precision): {summary['best_model']} ({search.best_score_:.4f})")
    print(f"Comparacion de modelos: {MODEL_DIR / 'model_comparison.csv'}")
    print(f"Modelo final: {final_path}")
    return final_path, model_comparison


if __name__ == "__main__":
    train_models()
