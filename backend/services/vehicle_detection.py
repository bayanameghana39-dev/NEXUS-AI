
from pathlib import Path
from ultralytics import YOLO
import cv2

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "NEXUS_AI"
    / "models"
    / "vehicle_detection_best.pt"
)

# Load the existing trained YOLO model (read-only)
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))


def detect_vehicles(image_path):
    """
    Detect vehicles in an image.
    Does not save or modify any project results.
    """

    if not Path(image_path).is_file():
        raise FileNotFoundError("Input image not found.")

    results = model.predict(
        source=str(image_path),
        save=False,
        verbose=False,
        device="cpu"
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
                ]
            })

    return {
        "total_vehicles": len(detections),
        "detections": detections
    }
def analyze_video(video_path):
    """
    Analyze an uploaded video using the existing YOLO model.
    Does not save or modify project results.
    """

    if not Path(video_path).is_file():
        raise FileNotFoundError("Input video not found.")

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
                    device="cpu"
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
        "vehicle_counts": vehicle_counts
    }
