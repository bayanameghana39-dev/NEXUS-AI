import gc
import os
from pathlib import Path
import tempfile
import threading

import cv2

from backend.services.asset_manager import ensure_asset

_yolo_lock = threading.Lock()
_yolo_model = None


def unload_yolo_model():
    """Release loaded PyTorch/YOLO model to free RAM."""
    global _yolo_model

    with _yolo_lock:
        was_loaded = _yolo_model is not None
        _yolo_model = None

    if was_loaded:
        gc.collect()


def _get_yolo_model():
    """Lazily download and load the trained YOLO model on first use."""
    global _yolo_model

    if _yolo_model is not None:
        return _yolo_model

    from backend.services.traffic_prediction import unload_prediction_artifacts
    unload_prediction_artifacts()

    with _yolo_lock:
        if _yolo_model is None:
            os.environ.setdefault(
                "YOLO_CONFIG_DIR",
                os.path.join(tempfile.gettempdir(), "Ultralytics"),
            )
            import torch
            torch.set_num_threads(1)
            from ultralytics import YOLO

            model_path = ensure_asset("yolo_model")
            if not Path(model_path).is_file():
                raise FileNotFoundError(f"YOLO model not found: {model_path}")

            _yolo_model = YOLO(str(model_path))

    return _yolo_model


def detect_vehicles(image_path):
    """
    Detect vehicles in an image.
    Does not save or modify any project results.
    """
    if not Path(image_path).is_file():
        raise FileNotFoundError("Input image not found.")

    model = _get_yolo_model()
    results = model.predict(
        source=str(image_path),
        save=False,
        verbose=False,
        device="cpu",
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            coordinates = box.xyxy[0].tolist()

            detections.append({
                "vehicle": model.names[class_id],
                "confidence": round(confidence, 4),
                "bounding_box": [
                    round(float(value), 2)
                    for value in coordinates
                ],
            })

    return {
        "total_vehicles": len(detections),
        "detections": detections,
    }


def analyze_video(video_path):
    """
    Analyze an uploaded video using the existing YOLO model.
    Does not save or modify project results.
    """
    if not Path(video_path).is_file():
        raise FileNotFoundError("Input video not found.")

    model = _get_yolo_model()
    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        raise ValueError("Could not open the uploaded video.")

    vehicle_counts = {}
    total_vehicles = 0
    frames_analyzed = 0
    frame_number = 0

    try:
        while frames_analyzed < 300:
            success, frame = video.read()

            if not success:
                break

            # Analyze every 10th frame
            if frame_number % 10 == 0:
                results = model.predict(
                    source=frame,
                    save=False,
                    verbose=False,
                    device="cpu",
                )

                for result in results:
                    if result.boxes is None:
                        continue

                    for box in result.boxes:
                        class_id = int(box.cls[0].item())
                        vehicle_name = model.names[class_id]

                        vehicle_counts[vehicle_name] = (
                            vehicle_counts.get(vehicle_name, 0) + 1
                        )

                        total_vehicles += 1

                frames_analyzed += 1

            frame_number += 1

    finally:
        video.release()

    return {
        "frames_analyzed": frames_analyzed,
        "total_vehicles": total_vehicles,
        "vehicle_counts": vehicle_counts,
    }
