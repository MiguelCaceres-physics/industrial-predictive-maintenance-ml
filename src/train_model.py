from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/train.csv")
TEST_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/test.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = REPORTS_DIR / "model_metrics.csv"
REPORT_PATH = REPORTS_DIR / "best_model_report.txt"

TARGET_COLUMN = "machine_failure"
RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load train and test datasets.
    """
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "No se han encontrado train.csv y test.csv.\n"
            "Ejecuta primero: python src/preprocessing.py"
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    return train_df, test_df


def split_features_target(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split dataframes into X_train, X_test, y_train and y_test.
    """
    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    return X_train, X_test, y_train, y_test


def make_one_hot_encoder() -> OneHotEncoder:
    """
    Create OneHotEncoder compatible with different scikit-learn versions.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build preprocessing pipeline:
    - Numerical columns: StandardScaler
    - Categorical columns: OneHotEncoder
    """
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()

    print("Variables numéricas:")
    print(numerical_features)

    print("\nVariables categóricas:")
    print(categorical_features)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", make_one_hot_encoder(), categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


def get_models() -> dict:
    """
    Define candidate models.
    """
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
    }

    return models


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Evaluate a trained model.
    """
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_score)
    else:
        roc_auc = np.nan

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc,
    }

    return metrics


def train_and_compare_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, Pipeline, str]:
    """
    Train all models and select the best one according to F1-score.
    """
    preprocessor = build_preprocessor(X_train)
    models = get_models()

    results = []
    trained_models = {}

    for model_name, estimator in models.items():
        print(f"\nEntrenando modelo: {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(pipeline, X_test, y_test)
        metrics["model"] = model_name

        results.append(metrics)
        trained_models[model_name] = pipeline

        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-score:  {metrics['f1']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    results_df = pd.DataFrame(results)
    results_df = results_df[
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    ]

    best_model_name = results_df.sort_values(
        by="f1",
        ascending=False,
    ).iloc[0]["model"]

    best_model = trained_models[best_model_name]

    return results_df, best_model, best_model_name


def save_outputs(
    results_df: pd.DataFrame,
    best_model: Pipeline,
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Save metrics, best model and classification report.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(METRICS_PATH, index=False)
    joblib.dump(best_model, BEST_MODEL_PATH)

    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("Industrial Predictive Maintenance ML\n")
        f.write("====================================\n\n")
        f.write(f"Best model: {best_model_name}\n\n")
        f.write("Model metrics:\n")
        f.write(results_df.to_string(index=False))
        f.write("\n\nConfusion matrix:\n")
        f.write(str(cm))
        f.write("\n\nClassification report:\n")
        f.write(report)

    print("\nArchivos guardados:")
    print(f"- Métricas: {METRICS_PATH}")
    print(f"- Mejor modelo: {BEST_MODEL_PATH}")
    print(f"- Informe: {REPORT_PATH}")


def main() -> None:
    print("Cargando datos...")
    train_df, test_df = load_data()

    X_train, X_test, y_train, y_test = split_features_target(train_df, test_df)

    print("\nTamaño del conjunto de entrenamiento:")
    print(X_train.shape)

    print("\nTamaño del conjunto de test:")
    print(X_test.shape)

    results_df, best_model, best_model_name = train_and_compare_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("\nResumen comparativo:")
    print(results_df)

    print(f"\nMejor modelo según F1-score: {best_model_name}")

    save_outputs(
        results_df,
        best_model,
        best_model_name,
        X_test,
        y_test,
    )


if __name__ == "__main__":
    main()
