import argparse
from collections import deque
import csv
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

from backend.services.asset_manager import ensure_asset, run_ml_worker_task

_cached_tf_artifacts = None


def unload_prediction_artifacts():
    """Compatibility no-op: prediction runs in an isolated subprocess that frees all RAM on exit."""
    gc.collect()


def _read_latest_traffic_rows(dataset_path, steps=12):
    """Read only the header and last `steps` non-empty rows using csv (no pandas overhead)."""
    import numpy as np

    with open(dataset_path, "r", encoding="utf-8", newline="") as csv_file:
        header = csv_file.readline()
        if not header:
            raise ValueError("Traffic dataset is empty.")

        tail_lines = deque(maxlen=steps)
        for line in csv_file:
            if line.strip():
                tail_lines.append(line)

    if len(tail_lines) < steps:
        raise ValueError(f"Expected at least {steps} rows in traffic dataset.")

    rows = []
    for row in csv.reader(tail_lines):
        if len(row) <= 1:
            continue
        rows.append([float(value) for value in row[1:]])

    traffic_data = np.asarray(rows, dtype=np.float32)
    if traffic_data.shape != (steps, 207):
        raise ValueError("Expected exactly 207 traffic sensors.")

    return traffic_data


def _load_prediction_artifacts():
    """Load and cache LSTM model and scaler inside this TF worker process."""
    global _cached_tf_artifacts
    if _cached_tf_artifacts is not None:
        return _cached_tf_artifacts

    import joblib

    os.environ.setdefault(
        "KERAS_HOME",
        os.path.join(tempfile.gettempdir(), "keras_home"),
    )
    import tensorflow as tf

    model_path = ensure_asset("lstm_model")
    scaler_path = ensure_asset("scaler")
    model = tf.keras.models.load_model(model_path, compile=False)
    scaler = joblib.load(scaler_path)
    _cached_tf_artifacts = (model, scaler)
    return _cached_tf_artifacts


def _run_prediction_worker():
    """Execute LSTM traffic prediction inside the current process."""
    import numpy as np

    dataset_path = ensure_asset("dataset")
    model, scaler = _load_prediction_artifacts()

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


def predict_traffic():
    """Run 3-step traffic prediction on the persistent swapping TensorFlow worker."""
    if os.getenv("NEXUS_INLINE_ML") == "1":
        return _run_prediction_worker()

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as output_file:
        output_path = output_file.name

    try:
        run_ml_worker_task(
            "tf",
            "backend.services.traffic_prediction",
            {"output": output_path},
            timeout=95,
        )

        if not Path(output_path).is_file() or Path(output_path).stat().st_size == 0:
            raise RuntimeError("Traffic prediction worker returned empty output.")

        with open(output_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if payload.get("status") != "ok":
            raise RuntimeError(payload.get("message") or "Traffic prediction failed.")

        return payload["data"]
    finally:
        if os.path.exists(output_path):
            os.remove(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.daemon:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            req_id = req["id"]
            output_path = req.get("output")
            try:
                data = _run_prediction_worker()
                result_payload = {"status": "ok", "data": data}
            except Exception as exc:
                result_payload = {"status": "error", "message": str(exc)}

            if output_path:
                with open(output_path, "w", encoding="utf-8") as handle:
                    json.dump(result_payload, handle)

            print(f"NEXUS_DONE:{req_id}", flush=True)
        sys.exit(0)

    try:
        data = _run_prediction_worker()
        result_payload = {"status": "ok", "data": data}
        exit_code = 0
    except Exception as exc:
        result_payload = {"status": "error", "message": str(exc)}
        exit_code = 1

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result_payload, handle)

    sys.exit(exit_code)
