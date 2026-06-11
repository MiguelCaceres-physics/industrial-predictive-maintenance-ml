# Industrial Predictive Maintenance ML

Proyecto de Machine Learning aplicado al mantenimiento predictivo industrial a partir de datos de sensores.

El objetivo es predecir fallos de maquinaria utilizando variables como temperatura, velocidad de rotación, torque y desgaste de herramienta. El proyecto incluye análisis exploratorio, preprocesado, entrenamiento de modelos, evaluación de métricas y una futura interfaz de predicción mediante Streamlit y FastAPI.

## Objetivos

- Analizar datos industriales de sensores.
- Predecir fallos de maquinaria mediante modelos de clasificación.
- Comparar distintos algoritmos de Machine Learning.
- Evaluar el rendimiento mediante métricas como precision, recall, F1-score y ROC-AUC.
- Desplegar el modelo mediante una aplicación sencilla.

## Dataset

Se utiliza el dataset AI4I 2020 Predictive Maintenance Dataset, que contiene datos sintéticos realistas de mantenimiento predictivo industrial.

Variables principales:

- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]
- Machine failure
- TWF
- HDF
- PWF
- OSF
- RNF

## Estructura del proyecto

```text
industrial-predictive-maintenance-ml/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── app/
│   ├── streamlit_app.py
│   └── api.py
├── models/
├── reports/
│   └── figures/
├── README.md
├── requirements.txt
└── .gitignore
## Streamlit application

The trained model can also be used through an interactive Streamlit application:

```bash
streamlit run app/streamlit_app.py
The user can modify the machine sensor values from the sidebar and obtain:

Predicted class.
Failure probability.
Qualitative risk level.
## FastAPI service

The trained model can also be exposed as an API using FastAPI:

```bash
uvicorn app.api:app --reload
```

Once the server is running, the interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

Example request:

```json
{
  "product_type": "L",
  "air_temperature_k": 303.5,
  "process_temperature_k": 313.2,
  "rotational_speed_rpm": 1200,
  "torque_nm": 65.0,
  "tool_wear_min": 220
}
```

Example response:

```json
{
  "prediction": "Failure",
  "failure_probability": 0.9969,
  "risk_level": "Critical risk"
}
```
## Demo

![Streamlit demo](reports/screenshots/streamlit_demo.png)
## Results

The trained models were compared using precision, recall, F1-score and ROC-AUC.  
The best model was selected according to F1-score due to the class imbalance of the failure detection problem.
![Model metrics comparison](src/reports/figures/model_metrics_comparison.png)
![Confusion matrix](src/reports/figures/confusion_matrix.png)
![ROC curve](src/reports/figures/roc_curve.png)
