"""Evaluacion del modelo final en el conjunto de prueba reservado."""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_processing import TARGET
from src.training import MODEL_DIR, TEST_FILE


def evaluate_final_model() -> dict[str, float]:
    """Calcula metricas, graficos e importancia de variables con datos de prueba."""
    model_path = MODEL_DIR / "final_model.joblib"
    if not model_path.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "Faltan el modelo o los datos de prueba. Ejecuta primero src/training.py."
        )

    test = pd.read_csv(TEST_FILE)
    x_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].astype(int)
    model = joblib.load(model_path)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No suscripcion", "Suscripcion"],
        output_dict=True,
        zero_division=0,
    )
    (MODEL_DIR / "classification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    pd.DataFrame(
        matrix,
        index=["Real: no", "Real: si"],
        columns=["Predicho: no", "Predicho: si"],
    ).to_csv(MODEL_DIR / "confusion_matrix.csv")
    ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["No suscripcion", "Suscripcion"]
    ).plot(cmap="Blues", values_format="d")
    plt.title("Matriz de confusion - conjunto de prueba")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"Average precision = {metrics['average_precision']:.3f}")
    plt.axhline(y_test.mean(), color="gray", linestyle="--", label="Prevalencia positiva")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curva precision-recall - conjunto de prueba")
    plt.legend()
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "precision_recall_curve.png", dpi=150)
    plt.close()

    sample_size = min(1_000, len(x_test))
    sample = x_test.sample(n=sample_size, random_state=42)
    sample_target = y_test.loc[sample.index]
    importance = permutation_importance(
        model,
        sample,
        sample_target,
        n_repeats=3,
        random_state=42,
        scoring="average_precision",
        n_jobs=1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": x_test.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_frame.to_csv(MODEL_DIR / "permutation_importance.csv", index=False)

    print(f"Metricas sobre {len(test):,} observaciones de prueba:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Resultados y graficos: {MODEL_DIR}")
    print(f"Importancia de variables: {MODEL_DIR / 'permutation_importance.csv'}")
    return metrics


if __name__ == "__main__":
    evaluate_final_model()
