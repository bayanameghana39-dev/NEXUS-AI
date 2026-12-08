
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "NEXUS_AI" / "models" / "metr_la_lstm.keras"
SCALER_PATH = BASE_DIR / "NEXUS_AI" / "models" / "metr_la_scaler.pkl"
DATASET_PATH = BASE_DIR / "NEXUS_AI" / "datasets" / "METR-LA.csv"

# Load existing trained files (read-only)
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

scaler = joblib.load(SCALER_PATH)


def predict_traffic():
    # Read existing dataset
    data = pd.read_csv(DATASET_PATH)

    # Remove timestamp column
    traffic_data = data.iloc[:, 1:].astype(float)

    if traffic_data.shape[1] != 207:
        raise ValueError("Expected exactly 207 traffic sensors.")

    # Use the latest 12 time steps
    latest_data = traffic_data.tail(12).to_numpy()

    # Apply the existing scaler
    scaled_data = scaler.transform(latest_data)

    # Prepare LSTM input
    model_input = np.expand_dims(scaled_data, axis=0)

    # Predict next 3 time steps
    predictions = model.predict(model_input, verbose=0)

    # Convert predictions back to original scale
    predictions = predictions.reshape(-1, 207)
    predictions = scaler.inverse_transform(predictions)

    return {
        "sensor_count": 207,
        "prediction_steps": 3,
        "interval_minutes": 5,
        "predictions": predictions.tolist()
    }
