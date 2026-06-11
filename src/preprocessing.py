from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


INPUT_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/ai4i_clean.csv")
TRAIN_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/train.csv")
TEST_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/test.csv")

TARGET_COLUMN = "machine_failure"

ID_COLUMNS = [
    "udi",
    "product_id",
]

LEAKAGE_COLUMNS = [
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
]


def load_clean_data(path: Path = INPUT_PATH) -> pd.DataFrame:
    """
    Load the cleaned AI4I dataset.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No se ha encontrado el archivo {path}.\n"
            "Ejecuta primero: python src/data_loader.py"
        )

    return pd.read_csv(path)


def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Select input features and target variable.

    Failure-mode columns are removed to avoid data leakage, because they directly
    describe specific failure mechanisms related to the target.
    """
    df = df.copy()

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"No se ha encontrado la columna objetivo '{TARGET_COLUMN}'.\n"
            f"Columnas disponibles: {list(df.columns)}"
        )

    columns_to_drop = [TARGET_COLUMN]

    for column in ID_COLUMNS + LEAKAGE_COLUMNS:
        if column in df.columns:
            columns_to_drop.append(column)

    X = df.drop(columns=columns_to_drop)
    y = df[TARGET_COLUMN]

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into train and test sets using stratification.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values

    return train_df, test_df


def save_split(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """
    Save train and test datasets.
    """
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print(f"Train guardado en: {TRAIN_PATH}")
    print(f"Test guardado en:  {TEST_PATH}")


def print_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """
    Print a basic summary of the resulting split.
    """
    print("\nResumen del preprocesado")
    print("------------------------")
    print(f"Filas train: {train_df.shape[0]}")
    print(f"Filas test:  {test_df.shape[0]}")
    print(f"Columnas finales: {list(train_df.columns)}")

    print("\nDistribución del target en train:")
    print(train_df[TARGET_COLUMN].value_counts(normalize=True).round(4))

    print("\nDistribución del target en test:")
    print(test_df[TARGET_COLUMN].value_counts(normalize=True).round(4))


def main() -> None:
    print(f"Cargando dataset limpio desde: {INPUT_PATH}")
    df = load_clean_data()

    print("Seleccionando variables...")
    X, y = select_features(df)

    print("Dividiendo en train/test...")
    train_df, test_df = split_data(X, y)

    save_split(train_df, test_df)
    print_summary(train_df, test_df)


if __name__ == "__main__":
    main()
