import argparse
from pathlib import Path

import pandas as pd


RAW_DATA_PATH = Path("/home/marijuani/PORTFOLIO/data/raw/ai4i2020.csv")
PROCESSED_DATA_PATH = Path("/home/marijuani/PORTFOLIO/data/processed/ai4i_clean.csv")


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names:
    - lowercase
    - strip spaces
    - replace spaces with underscores
    - remove brackets and special symbols
    """
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("[", "", regex=False)
        .str.replace("]", "", regex=False)
        .str.replace("/", "_", regex=False)
    )

    return df


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load raw CSV data.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No se ha encontrado el archivo: {path}\n"
            f"Coloca el dataset en data/raw/ai4i2020.csv"
        )

    df = pd.read_csv(path)
    return df


def basic_validation(df: pd.DataFrame) -> None:
    """
    Basic checks to verify that the expected target column exists.
    """
    expected_target = "machine_failure"

    if expected_target not in df.columns:
        raise ValueError(
            f"No se ha encontrado la columna objetivo '{expected_target}'.\n"
            f"Columnas disponibles: {list(df.columns)}"
        )

    print("Validación básica completada.")
    print(f"Número de filas: {df.shape[0]}")
    print(f"Número de columnas: {df.shape[1]}")
    print(f"Columnas: {list(df.columns)}")
    print()
    print("Distribución de la variable objetivo:")
    print(df[expected_target].value_counts())


def save_processed_data(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> None:
    """
    Save cleaned dataframe.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Dataset limpio guardado en: {path}")


def main(input_path: str | None = None) -> None:
    """
    Main execution function.
    """
    path = Path(input_path) if input_path else RAW_DATA_PATH

    print(f"Cargando dataset desde: {path}")
    df = load_raw_data(path)

    print("Limpiando nombres de columnas...")
    df = clean_column_names(df)

    basic_validation(df)
    save_processed_data(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Carga y limpieza inicial del dataset AI4I 2020."
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Ruta opcional al archivo CSV original."
    )

    args = parser.parse_args()
    main(args.input)
