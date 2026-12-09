import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from backend.services.asset_manager import BASE_DIR, ensure_asset, get_ml_process_lock

MAX_VIDEO_SAMPLED_FRAMES = 15
MAX_VIDEO_BUDGET_SECONDS = 55.0


def unload_yolo_model():
    """Compatibility no-op: YOLO runs in an isolated subprocess that frees all RAM on exit."""
    gc.collect()


def _load_yolo_model():
    """Download if needed and load the trained YOLO model on CPU."""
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

    return YOLO(str(model_path))


def _run_image_detection_worker(image_path):
    """Run vehicle detection on a single image inside the current process."""
    if not Path(image_path).is_file():
        raise FileNotFoundError("Input image not found.")

    model = _load_yolo_model()
    results = model.predict(
        source=str(image_path),
        save=False,
        verbose=False,
        device="cpu",
        imgsz=416,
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


def _run_video_analysis_worker(video_path):
    """Analyze a video inside the current process with frame-stride and time budgeting."""
    if not Path(video_path).is_file():
        raise FileNotFoundError("Input video not found.")

    import cv2

    model = _load_yolo_model()
    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        raise ValueError("Could not open the uploaded video.")

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = 10
    if total_frames > 0:
        stride = max(10, total_frames // MAX_VIDEO_SAMPLED_FRAMES)

    vehicle_counts = {}
    total_vehicles = 0
    frames_analyzed = 0
    frame_number = 0
    started_at = time.monotonic()

    try:
        while frames_analyzed < MAX_VIDEO_SAMPLED_FRAMES:
            if frames_analyzed > 0 and (time.monotonic() - started_at) >= MAX_VIDEO_BUDGET_SECONDS:
                break

            success, frame = video.read()
            if not success:
                break

            if frame_number % stride == 0:
                height, width = frame.shape[:2]
                if width > 640:
                    scale = 640.0 / width
                    frame = cv2.resize(
                        frame,
                        (640, max(1, int(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )

                results = model.predict(
                    source=frame,
                    save=False,
                    verbose=False,
                    device="cpu",
                    imgsz=416,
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


def _invoke_worker(mode, input_path):
    """Run image or video YOLO worker in a short-lived subprocess and parse JSON output."""
    if os.getenv("NEXUS_INLINE_ML") == "1":
        if mode == "image":
            return _run_image_detection_worker(input_path)
        return _run_video_analysis_worker(input_path)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as output_file:
        output_path = output_file.name

    try:
        with get_ml_process_lock():
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "backend.services.vehicle_detection",
                    "--mode",
                    mode,
                    "--input",
                    str(input_path),
                    "--output",
                    output_path,
                ],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                timeout=110,
            )

        if not Path(output_path).is_file() or Path(output_path).stat().st_size == 0:
            detail = (completed.stderr or completed.stdout or "").strip().splitlines()
            tail = detail[-1] if detail else f"exit code {completed.returncode}"
            raise RuntimeError(f"Vehicle detection worker failed ({tail}).")

        with open(output_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if payload.get("status") != "ok":
            raise RuntimeError(payload.get("message") or "Vehicle detection failed.")

        return payload["data"]
    except subprocess.TimeoutExpired:
        raise RuntimeError("Vehicle processing timed out on server.")
    finally:
        if os.path.exists(output_path):
            os.remove(output_path)


def detect_vehicles(image_path):
    """Detect vehicles in an image without modifying project results."""
    return _invoke_worker("image", image_path)


def analyze_video(video_path):
    """Analyze an uploaded video using the trained YOLO model without modifying project results."""
    return _invoke_worker("video", video_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("image", "video"), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        if args.mode == "image":
            data = _run_image_detection_worker(args.input)
        else:
            data = _run_video_analysis_worker(args.input)
        result_payload = {"status": "ok", "data": data}
        exit_code = 0
    except Exception as exc:
        result_payload = {"status": "error", "message": str(exc)}
        exit_code = 1

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result_payload, handle)

    sys.exit(exit_code)
