import argparse
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("/home/marijuani/PORTFOLIO/src/models/best_model.joblib")


def load_model():
    """
    Load trained model pipeline.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se ha encontrado el modelo en {MODEL_PATH}.\n"
            "Ejecuta primero: python src/train_model.py"
        )

    return joblib.load(MODEL_PATH)


def build_input_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    """
    Build a dataframe with the same structure used during training.
    """
    data = {
        "type": [args.type],
        "air_temperature_k": [args.air_temperature],
        "process_temperature_k": [args.process_temperature],
        "rotational_speed_rpm": [args.rotational_speed],
        "torque_nm": [args.torque],
        "tool_wear_min": [args.tool_wear],
    }

    return pd.DataFrame(data)


def classify_risk(probability: float) -> str:
    """
    Convert failure probability into a qualitative risk level.
    """
    if probability < 0.20:
        return "Low risk"
    if probability < 0.50:
        return "Moderate risk"
    if probability < 0.80:
        return "High risk"

    return "Critical risk"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict machine failure probability from sensor data."
    )

    parser.add_argument(
        "--type",
        type=str,
        required=True,
        choices=["L", "M", "H"],
        help="Machine product type: L, M or H.",
    )

    parser.add_argument(
        "--air-temperature",
        type=float,
        required=True,
        help="Air temperature in Kelvin.",
    )

    parser.add_argument(
        "--process-temperature",
        type=float,
        required=True,
        help="Process temperature in Kelvin.",
    )

    parser.add_argument(
        "--rotational-speed",
        type=float,
        required=True,
        help="Rotational speed in rpm.",
    )

    parser.add_argument(
        "--torque",
        type=float,
        required=True,
        help="Torque in Nm.",
    )

    parser.add_argument(
        "--tool-wear",
        type=float,
        required=True,
        help="Tool wear in minutes.",
    )

    args = parser.parse_args()

    model = load_model()
    input_df = build_input_dataframe(args)

    prediction = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0, 1]
    else:
        probability = float(prediction)

    risk_level = classify_risk(probability)

    label = "Failure" if prediction == 1 else "No failure"

    print("\nIndustrial Predictive Maintenance Prediction")
    print("--------------------------------------------")
    print(f"Prediction: {label}")
    print(f"Failure probability: {probability:.4f}")
    print(f"Risk level: {risk_level}")

    print("\nInput data:")
    print(input_df.to_string(index=False))


if __name__ == "__main__":
    main()
