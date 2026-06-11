from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


TEST_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/test.csv")
MODEL_PATH = Path("/home/marijuani/PORTFOLIO/src/models/best_model.joblib")
METRICS_PATH = Path("/home/marijuani/PORTFOLIO/src/reports/model_metrics.csv")
FIGURES_DIR = Path("/home/marijuani/PORTFOLIO/src/reports/figures")

TARGET_COLUMN = "machine_failure"


def load_test_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Load test data and split into features and target.
    """
    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"No se ha encontrado {TEST_PATH}.\n"
            "Ejecuta primero: python src/preprocessing.py"
        )

    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    return X_test, y_test


def load_model():
    """
    Load trained model pipeline.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se ha encontrado {MODEL_PATH}.\n"
            "Ejecuta primero: python src/train_model.py"
        )

    return joblib.load(MODEL_PATH)


def plot_confusion_matrix(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """
    Generate and save confusion matrix.
    """
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No failure", "Failure"],
    )

    display.plot(ax=ax, values_format="d")

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    output_path = FIGURES_DIR / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Matriz de confusión guardada en: {output_path}")


def plot_roc_curve(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """
    Generate and save ROC curve.
    """
    if not hasattr(model, "predict_proba"):
        print("El modelo no tiene predict_proba. Se omite la curva ROC.")
        return

    y_score = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_score)

    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        y_test,
        y_score,
        ax=ax,
    )

    ax.set_title(f"ROC Curve | AUC = {auc:.3f}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    output_path = FIGURES_DIR / "roc_curve.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Curva ROC guardada en: {output_path}")


def plot_metrics_comparison() -> None:
    """
    Generate and save bar plot comparing model metrics.
    """
    if not METRICS_PATH.exists():
        print(f"No se ha encontrado {METRICS_PATH}. Se omite comparación de métricas.")
        return

    metrics_df = pd.read_csv(METRICS_PATH)

    metrics_to_plot = ["precision", "recall", "f1", "roc_auc"]
    available_metrics = [m for m in metrics_to_plot if m in metrics_df.columns]

    if not available_metrics:
        print("No hay métricas disponibles para representar.")
        return

    plot_df = metrics_df.set_index("model")[available_metrics]

    fig, ax = plt.subplots(figsize=(9, 5))

    plot_df.plot(kind="bar", ax=ax)

    ax.set_title("Model Metrics Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric")
    ax.grid(axis="y", alpha=0.3)

    output_path = FIGURES_DIR / "model_metrics_comparison.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Comparación de métricas guardada en: {output_path}")


def get_feature_names(model, X_test: pd.DataFrame) -> list[str]:
    """
    Recover feature names after preprocessing.
    """
    preprocessor = model.named_steps["preprocessor"]

    try:
        feature_names = preprocessor.get_feature_names_out()
        feature_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]
        return feature_names

    except Exception:
        return X_test.columns.tolist()


def plot_feature_importance(model, X_test: pd.DataFrame) -> None:
    """
    Generate and save feature importance or coefficient plot when available.
    """
    classifier = model.named_steps["classifier"]
    feature_names = get_feature_names(model, X_test)

    importance = None
    title = None

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
        title = "Feature Importance"

    elif hasattr(classifier, "coef_"):
        importance = np.abs(classifier.coef_[0])
        title = "Absolute Feature Coefficients"

    else:
        print("El modelo no proporciona importancia de variables. Se omite esta figura.")
        return

    if len(importance) != len(feature_names):
        print("No coincide el número de variables con las importancias. Se omite esta figura.")
        return

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    )

    importance_df = importance_df.sort_values("importance", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.barh(importance_df["feature"], importance_df["importance"])

    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.3)

    output_path = FIGURES_DIR / "feature_importance.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Importancia de variables guardada en: {output_path}")


def print_evaluation_summary(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """
    Print final evaluation summary in terminal.
    """
    y_pred = model.predict(X_test)

    print("\nInforme de clasificación del mejor modelo")
    print("-----------------------------------------")
    print(classification_report(y_test, y_pred, zero_division=0))


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Cargando datos de test...")
    X_test, y_test = load_test_data()

    print("Cargando mejor modelo...")
    model = load_model()

    print_evaluation_summary(model, X_test, y_test)

    print("\nGenerando figuras...")
    plot_confusion_matrix(model, X_test, y_test)
    plot_roc_curve(model, X_test, y_test)
    plot_metrics_comparison()
    plot_feature_importance(model, X_test)

    print("\nEvaluación completada.")


if __name__ == "__main__":
    main()
