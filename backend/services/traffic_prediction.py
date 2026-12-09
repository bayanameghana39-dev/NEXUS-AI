from collections import deque
import gc
import io
import threading

import joblib
import numpy as np
import pandas as pd

from backend.services.asset_manager import ensure_asset

_model_lock = threading.Lock()
_lstm_model = None
_scaler = None


def unload_prediction_artifacts():
    """Release loaded TensorFlow/Keras prediction artifacts to free RAM."""
    global _lstm_model, _scaler

    with _model_lock:
        was_loaded = _lstm_model is not None or _scaler is not None
        _lstm_model = None
        _scaler = None

    if was_loaded:
        try:
            import tensorflow as tf
            tf.keras.backend.clear_session()
        except Exception:
            pass
        gc.collect()


def _get_prediction_artifacts():
    """Lazily download and load the LSTM model and scaler on first use."""
    global _lstm_model, _scaler

    if _lstm_model is not None and _scaler is not None:
        return _lstm_model, _scaler

    from backend.services.vehicle_detection import unload_yolo_model
    unload_yolo_model()

    with _model_lock:
        if _lstm_model is None or _scaler is None:
            import tensorflow as tf

            model_path = ensure_asset("lstm_model")
            scaler_path = ensure_asset("scaler")

            _lstm_model = tf.keras.models.load_model(model_path, compile=False)
            _scaler = joblib.load(scaler_path)

    return _lstm_model, _scaler


def _read_latest_traffic_rows(dataset_path, steps=12):
    """Read only the header and last `steps` non-empty rows to keep memory low."""
    with open(dataset_path, "r", encoding="utf-8") as csv_file:
        header = csv_file.readline()
        if not header:
            raise ValueError("Traffic dataset is empty.")

        tail_lines = deque(maxlen=steps)
        for line in csv_file:
            if line.strip():
                tail_lines.append(line)

    if len(tail_lines) < steps:
        raise ValueError(f"Expected at least {steps} rows in traffic dataset.")

    csv_buffer = io.StringIO(header + "".join(tail_lines))
    data = pd.read_csv(csv_buffer)
    traffic_data = data.iloc[:, 1:].astype(float)

    if traffic_data.shape[1] != 207:
        raise ValueError("Expected exactly 207 traffic sensors.")

    return traffic_data.to_numpy()


def predict_traffic():
    """Run 3-step traffic prediction using the trained LSTM model and dataset."""
    model, scaler = _get_prediction_artifacts()
    dataset_path = ensure_asset("dataset")

    latest_data = _read_latest_traffic_rows(dataset_path, steps=12)
    scaled_data = scaler.transform(latest_data)
    model_input = np.expand_dims(scaled_data, axis=0)

    predictions = model.predict(model_input, verbose=0)
    predictions = predictions.reshape(-1, 207)
    predictions = scaler.inverse_transform(predictions)

    return {
        "sensor_count": 207,
        "prediction_steps": 3,
        "interval_minutes": 5,
        "predictions": predictions.tolist(),
    }
