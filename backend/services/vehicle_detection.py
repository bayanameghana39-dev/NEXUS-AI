import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from backend.services.asset_manager import ensure_asset, run_ml_worker_task

MAX_VIDEO_SAMPLED_FRAMES = 5
MAX_VIDEO_BUDGET_SECONDS = 45.0
YOLO_IMGSZ = 640
YOLO_CONF = 0.10
YOLO_IOU = 0.50

_cached_yolo_pair = None


def unload_yolo_model():
    """Compatibility no-op: YOLO runs in an isolated subprocess that frees all RAM on exit."""
    gc.collect()


def _load_yolo_model():
    """Download if needed and cache the trained YOLO model within this worker process."""
    global _cached_yolo_pair
    if _cached_yolo_pair is not None:
        return _cached_yolo_pair

    os.environ.setdefault(
        "YOLO_CONFIG_DIR",
        os.path.join(tempfile.gettempdir(), "Ultralytics"),
    )
    import torch

    torch.set_num_threads(1)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
    from ultralytics import YOLO

    model_path = ensure_asset("yolo_model")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")

    _cached_yolo_pair = (torch, YOLO(str(model_path)))
    return _cached_yolo_pair


def _run_image_detection_worker(image_path):
    """Run vehicle detection on a single image inside the current process."""
    if not Path(image_path).is_file():
        raise FileNotFoundError("Input image not found.")

    torch, model = _load_yolo_model()
    with torch.inference_mode():
        results = model.predict(
            source=str(image_path),
            save=False,
            verbose=False,
            device="cpu",
            imgsz=YOLO_IMGSZ,
            conf=YOLO_CONF,
            iou=YOLO_IOU,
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


def _run_frames_analysis_worker(frame_paths):
    """Analyze pre-extracted video frame images inside the current process."""
    valid_paths = [path for path in frame_paths if Path(path).is_file()]
    if not valid_paths:
        raise ValueError("No valid video frames were provided.")

    torch, model = _load_yolo_model()
    vehicle_counts = {}
    total_vehicles = 0
    frames_analyzed = 0
    started_at = time.monotonic()

    for path in valid_paths[:MAX_VIDEO_SAMPLED_FRAMES]:
        if frames_analyzed > 0 and (time.monotonic() - started_at) >= MAX_VIDEO_BUDGET_SECONDS:
            break

        with torch.inference_mode():
            results = model.predict(
                source=str(path),
                save=False,
                verbose=False,
                device="cpu",
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                iou=YOLO_IOU,
            )

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                vehicle_name = model.names[class_id]
                vehicle_counts[vehicle_name] = vehicle_counts.get(vehicle_name, 0) + 1
                total_vehicles += 1

        frames_analyzed += 1

    return {
        "frames_analyzed": frames_analyzed,
        "total_vehicles": total_vehicles,
        "vehicle_counts": vehicle_counts,
    }


def _run_video_analysis_worker(video_path):
    """Analyze a video inside the current process with seeking, resize, and time budgeting."""
    if not Path(video_path).is_file():
        raise FileNotFoundError("Input video not found.")

    import cv2

    torch, model = _load_yolo_model()
    video = cv2.VideoCapture(str(video_path))
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        video.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not video.isOpened():
        raise ValueError("Could not open the uploaded video.")

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vehicle_counts = {}
    total_vehicles = 0
    frames_analyzed = 0
    started_at = time.monotonic()

    def _analyze_frame(frame):
        nonlocal total_vehicles, frames_analyzed
        height, width = frame.shape[:2]
        if width > 640:
            scale = 640.0 / width
            frame = cv2.resize(
                frame,
                (640, max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        with torch.inference_mode():
            results = model.predict(
                source=frame,
                save=False,
                verbose=False,
                device="cpu",
                imgsz=YOLO_IMGSZ,
                conf=YOLO_CONF,
                iou=YOLO_IOU,
            )

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                vehicle_name = model.names[class_id]
                vehicle_counts[vehicle_name] = vehicle_counts.get(vehicle_name, 0) + 1
                total_vehicles += 1

        frames_analyzed += 1

    try:
        if total_frames > 0:
            sample_count = min(MAX_VIDEO_SAMPLED_FRAMES, max(1, total_frames // 10 or 1))
            step = max(1, total_frames // sample_count)
            target_indices = [min(total_frames - 1, i * step) for i in range(sample_count)]
            for idx in target_indices:
                if frames_analyzed > 0 and (time.monotonic() - started_at) >= MAX_VIDEO_BUDGET_SECONDS:
                    break
                video.set(cv2.CAP_PROP_POS_FRAMES, idx)
                success, frame = video.read()
                if not success or frame is None:
                    continue
                _analyze_frame(frame)
                del frame
        else:
            frame_number = 0
            while frames_analyzed < MAX_VIDEO_SAMPLED_FRAMES:
                if frames_analyzed > 0 and (time.monotonic() - started_at) >= MAX_VIDEO_BUDGET_SECONDS:
                    break
                if frame_number % 15 == 0:
                    success, frame = video.read()
                    if not success or frame is None:
                        break
                    _analyze_frame(frame)
                    del frame
                else:
                    if not video.grab():
                        break
                frame_number += 1

    finally:
        video.release()

    return {
        "frames_analyzed": frames_analyzed,
        "total_vehicles": total_vehicles,
        "vehicle_counts": vehicle_counts,
    }


def _dispatch_worker_mode(mode, input_path):
    """Execute one YOLO worker task inside the current process."""
    if mode == "warmup":
        _load_yolo_model()
        return {"ready": True}
    if mode == "image":
        return _run_image_detection_worker(input_path)
    if mode == "frames":
        with open(input_path, "r", encoding="utf-8") as handle:
            return _run_frames_analysis_worker(json.load(handle))
    return _run_video_analysis_worker(input_path)


def _invoke_worker(mode, input_path):
    """Run image, video, or frames YOLO task on the persistent swapping YOLO worker."""
    if os.getenv("NEXUS_INLINE_ML") == "1":
        return _dispatch_worker_mode(mode, input_path)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as output_file:
        output_path = output_file.name

    try:
        run_ml_worker_task(
            "yolo",
            "backend.services.vehicle_detection",
            {"mode": mode, "input": str(input_path), "output": output_path},
            timeout=90,
        )

        if not Path(output_path).is_file() or Path(output_path).stat().st_size == 0:
            raise RuntimeError("Vehicle detection worker returned empty output.")

        with open(output_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if payload.get("status") != "ok":
            raise RuntimeError(payload.get("message") or "Vehicle detection failed.")

        return payload["data"]
    finally:
        if os.path.exists(output_path):
            os.remove(output_path)


def detect_vehicles(image_path):
    """Detect vehicles in an image without modifying project results."""
    return _invoke_worker("image", image_path)


def analyze_video(video_path):
    """Analyze an uploaded video using the trained YOLO model without modifying project results."""
    return _invoke_worker("video", video_path)


def analyze_video_frames(frame_paths):
    """Analyze a batch of pre-extracted video frame images without modifying project results."""
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", encoding="utf-8", delete=False) as list_file:
        json.dump([str(path) for path in frame_paths], list_file)
        manifest_path = list_file.name

    try:
        return _invoke_worker("frames", manifest_path)
    finally:
        if os.path.exists(manifest_path):
            os.remove(manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--mode", choices=("image", "video", "frames", "warmup"))
    parser.add_argument("--input")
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
                data = _dispatch_worker_mode(req.get("mode"), req.get("input", ""))
                result_payload = {"status": "ok", "data": data}
            except Exception as exc:
                result_payload = {"status": "error", "message": str(exc)}

            if output_path:
                with open(output_path, "w", encoding="utf-8") as handle:
                    json.dump(result_payload, handle)

            print(f"NEXUS_DONE:{req_id}", flush=True)
        sys.exit(0)

    try:
        data = _dispatch_worker_mode(args.mode, args.input)
        result_payload = {"status": "ok", "data": data}
        exit_code = 0
    except Exception as exc:
        result_payload = {"status": "error", "message": str(exc)}
        exit_code = 1

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result_payload, handle)

    sys.exit(exit_code)
