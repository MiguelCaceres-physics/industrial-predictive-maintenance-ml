from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_PATH = Path("/home/marijuani/PORTFOLIO/src/models/best_model.joblib")


app = FastAPI(
    title="Industrial Predictive Maintenance API",
    description="API for predicting machine failure from industrial sensor data.",
    version="1.0.0",
)


class MachineInput(BaseModel):
    product_type: Literal["L", "M", "H"] = Field(
        ...,
        description="Machine product type: L, M or H.",
        examples=["M"],
    )
    air_temperature_k: float = Field(
        ...,
        description="Air temperature in Kelvin.",
        examples=[298.1],
    )
    process_temperature_k: float = Field(
        ...,
        description="Process temperature in Kelvin.",
        examples=[308.6],
    )
    rotational_speed_rpm: float = Field(
        ...,
        description="Rotational speed in rpm.",
        examples=[1551],
    )
    torque_nm: float = Field(
        ...,
        description="Torque in Nm.",
        examples=[42.8],
    )
    tool_wear_min: float = Field(
        ...,
        description="Tool wear in minutes.",
        examples=[0],
    )


class PredictionOutput(BaseModel):
    prediction: str
    failure_probability: float
    risk_level: str


def load_model():
    """
    Load trained model pipeline.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se ha encontrado el modelo en {MODEL_PATH}. "
            "Ejecuta primero: python src/train_model.py"
        )

    return joblib.load(MODEL_PATH)


model = load_model()


def classify_risk(probability: float) -> str:
    """
    Convert failure probability into qualitative risk.
    """
    if probability < 0.20:
        return "Low risk"
    if probability < 0.50:
        return "Moderate risk"
    if probability < 0.80:
        return "High risk"

    return "Critical risk"


def build_input_dataframe(machine_input: MachineInput) -> pd.DataFrame:
    """
    Build input dataframe with the same feature names used during training.
    """
    return pd.DataFrame(
        {
            "type": [machine_input.product_type],
            "air_temperature_k": [machine_input.air_temperature_k],
            "process_temperature_k": [machine_input.process_temperature_k],
            "rotational_speed_rpm": [machine_input.rotational_speed_rpm],
            "torque_nm": [machine_input.torque_nm],
            "tool_wear_min": [machine_input.tool_wear_min],
        }
    )


@app.get("/")
def root():
    return {
        "message": "Industrial Predictive Maintenance API is running.",
        "docs": "/docs",
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(machine_input: MachineInput):
    input_df = build_input_dataframe(machine_input)

    prediction_value = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        failure_probability = float(model.predict_proba(input_df)[0, 1])
    else:
        failure_probability = float(prediction_value)

    prediction_label = "Failure" if prediction_value == 1 else "No failure"
    risk_level = classify_risk(failure_probability)

    return PredictionOutput(
        prediction=prediction_label,
        failure_probability=round(failure_probability, 4),
        risk_level=risk_level,
    )
