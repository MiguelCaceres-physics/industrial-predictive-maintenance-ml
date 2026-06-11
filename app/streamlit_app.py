from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path("/home/marijuani/PORTFOLIO/src/models/best_model.joblib")


@st.cache_resource
def load_model():
    """
    Load the trained model pipeline.
    """
    if not MODEL_PATH.exists():
        st.error(
            "No se ha encontrado el modelo entrenado. "
            "Ejecuta primero: python src/train_model.py"
        )
        st.stop()

    return joblib.load(MODEL_PATH)


def build_input_dataframe(
    product_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
) -> pd.DataFrame:
    """
    Build input dataframe with the same feature names used during training.
    """
    return pd.DataFrame(
        {
            "type": [product_type],
            "air_temperature_k": [air_temperature],
            "process_temperature_k": [process_temperature],
            "rotational_speed_rpm": [rotational_speed],
            "torque_nm": [torque],
            "tool_wear_min": [tool_wear],
        }
    )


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


def main() -> None:
    st.set_page_config(
        page_title="Industrial Predictive Maintenance ML",
        page_icon="⚙️",
        layout="centered",
    )

    st.title("Industrial Predictive Maintenance ML ⚙️")
    st.markdown(
        """
        This application predicts the probability of machine failure using
        industrial sensor data.
        """
    )

    model = load_model()

    st.sidebar.header("Machine sensor inputs")

    product_type = st.sidebar.selectbox(
        "Product type",
        options=["L", "M", "H"],
        index=1,
    )

    air_temperature = st.sidebar.slider(
        "Air temperature [K]",
        min_value=295.0,
        max_value=305.0,
        value=298.1,
        step=0.1,
    )

    process_temperature = st.sidebar.slider(
        "Process temperature [K]",
        min_value=305.0,
        max_value=315.0,
        value=308.6,
        step=0.1,
    )

    rotational_speed = st.sidebar.slider(
        "Rotational speed [rpm]",
        min_value=1000,
        max_value=3000,
        value=1551,
        step=1,
    )

    torque = st.sidebar.slider(
        "Torque [Nm]",
        min_value=3.0,
        max_value=80.0,
        value=42.8,
        step=0.1,
    )

    tool_wear = st.sidebar.slider(
        "Tool wear [min]",
        min_value=0,
        max_value=260,
        value=0,
        step=1,
    )

    input_df = build_input_dataframe(
        product_type=product_type,
        air_temperature=air_temperature,
        process_temperature=process_temperature,
        rotational_speed=rotational_speed,
        torque=torque,
        tool_wear=tool_wear,
    )

    st.subheader("Input data")
    st.dataframe(input_df, use_container_width=True)

    prediction = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0, 1]
    else:
        probability = float(prediction)

    risk_level = classify_risk(probability)

    st.subheader("Prediction result")

    col1, col2 = st.columns(2)

    with col1:
        label = "Failure" if prediction == 1 else "No failure"
        st.metric("Prediction", label)

    with col2:
        st.metric("Failure probability", f"{probability:.4f}")

    st.subheader("Risk level")

    if risk_level == "Low risk":
        st.success(f"Risk level: {risk_level}")
    elif risk_level == "Moderate risk":
        st.warning(f"Risk level: {risk_level}")
    elif risk_level == "High risk":
        st.warning(f"Risk level: {risk_level}")
    else:
        st.error(f"Risk level: {risk_level}")

    st.progress(min(probability, 1.0))

    st.markdown("---")
    st.markdown(
        """
        **Model interpretation:**  
        A high failure probability suggests that the current machine conditions
        are similar to patterns associated with previous machine failures.
        """
    )


if __name__ == "__main__":
    main()
