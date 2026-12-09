import os
import threading
import requests
from dotenv import load_dotenv
from pathlib import Path
from flask import Flask, jsonify, request, Response, send_from_directory
from flask_cors import CORS
from backend.services.asset_manager import get_model_status, prewarm_model_files
from backend.services.traffic_prediction import predict_traffic
from backend.services.vehicle_detection import detect_vehicles, analyze_video, analyze_video_frames

app = Flask(__name__)

allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
cors_origins = "*" if allowed_origins == "*" else [
    origin.strip() for origin in allowed_origins.split(",") if origin.strip()
]
CORS(app, resources={r"/*": {"origins": cors_origins}})

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / "backend" / ".env")
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = BASE_DIR / "NEXUS_AI" / "models"
DATASET_DIR = BASE_DIR / "NEXUS_AI" / "datasets"
RESULTS_DIR = BASE_DIR / "NEXUS_AI" / "results"

if os.getenv("NEXUS_NO_PREWARM") != "1" and (not app.debug or os.getenv("WERKZEUG_RUN_MAIN") == "true"):
    threading.Thread(target=prewarm_model_files, daemon=True).start()


@app.route("/")
def home():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return send_from_directory(FRONTEND_DIR, "index.html")
    return jsonify({
        "project": "NEXUS AI",
        "message": "Traffic Monitoring Backend is running"
    })


@app.route("/config.js")
def frontend_config():
    return send_from_directory(FRONTEND_DIR, "config.js")


@app.route("/api/health")
def health_check():
    return jsonify({
        "project": "NEXUS AI",
        "status": "ok",
        "message": "Traffic Monitoring Backend is running"
    })


@app.route("/api/traffic/predict", methods=["GET"])
def traffic_prediction():
    try:
        result = predict_traffic()
        return jsonify({
            "status": "success",
            "message": "Traffic prediction completed",
            "data": result
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
@app.route("/api/vehicle/detect", methods=["POST"])
def vehicle_detection():
    import tempfile
    import os
    from flask import request

    if "image" not in request.files:
        return jsonify({
            "status": "error",
            "message": "Please upload an image."
        }), 400

    uploaded_image = request.files["image"]

    if not uploaded_image.filename:
        return jsonify({
            "status": "error",
            "message": "No image selected."
        }), 400

    temp_path = None

    try:
        suffix = Path(uploaded_image.filename).suffix.lower()

        if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
            return jsonify({
                "status": "error",
                "message": "Only JPG, JPEG, PNG and WEBP images are supported."
            }), 400

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:
            temp_path = temp_file.name
            uploaded_image.save(temp_path)

        result = detect_vehicles(temp_path)

        return jsonify({
            "status": "success",
            "message": "Vehicle detection completed",
            "data": result
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
@app.route("/api/vehicle/analyze-video", methods=["POST"])
def analyze_vehicle_video():
    import tempfile
    import os

    uploaded_frames = [
        f for f in request.files.getlist("frames")
        if f and f.filename
    ]
    if uploaded_frames:
        temp_paths = []
        try:
            for uploaded_frame in uploaded_frames[:8]:
                suffix = Path(uploaded_frame.filename).suffix.lower()
                if suffix not in [".jpg", ".jpeg", ".png", ".webp"]:
                    continue
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                    temp_paths.append(temp_file.name)
                    uploaded_frame.save(temp_file.name)

            if not temp_paths:
                return jsonify({
                    "status": "error",
                    "message": "No valid video frames uploaded."
                }), 400

            result = analyze_video_frames(temp_paths)
            return jsonify({
                "status": "success",
                "message": "Video analysis completed.",
                "data": result
            })
        except Exception as e:
            return jsonify({
                "status": "error",
                "message": str(e)
            }), 500
        finally:
            for path in temp_paths:
                if os.path.exists(path):
                    os.remove(path)

    if "video" not in request.files:
        return jsonify({
            "status": "error",
            "message": "Please upload a video."
        }), 400

    uploaded_video = request.files["video"]

    if not uploaded_video.filename:
        return jsonify({
            "status": "error",
            "message": "No video selected."
        }), 400

    temp_path = None

    try:
        suffix = Path(uploaded_video.filename).suffix.lower()

        if suffix not in [".mp4", ".avi", ".mov", ".mkv"]:
            return jsonify({
                "status": "error",
                "message": "Only MP4, AVI, MOV and MKV videos are supported."
            }), 400

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:
            temp_path = temp_file.name
            uploaded_video.save(temp_path)

        result = analyze_video(temp_path)

        return jsonify({
            "status": "success",
            "message": "Video analysis completed.",
            "data": result
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.route("/api/models/status")
def model_status():
    return jsonify(get_model_status())
def _clean_env(name):
    value = os.getenv(name)
    return value.strip(" \t\r\n\"'") if value else ""


@app.route("/api/traffic/live", methods=["GET"])
def live_traffic():
    try:
        api_key = _clean_env("TOMTOM_API_KEY")

        if not api_key:
            return jsonify({
                "status": "error",
                "message": "TomTom API key is missing."
            }), 500

        lat = request.args.get("lat", type=float)
        lon = request.args.get("lon", type=float)

        if lat is None or lon is None:
            return jsonify({
                "status": "error",
                "message": "Please provide latitude and longitude."
            }), 400

        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return jsonify({
                "status": "error",
                "message": "Invalid coordinates."
            }), 400

        url = (
            "https://api.tomtom.com/traffic/services/4/"
            "flowSegmentData/absolute/10/json"
        )

        response = requests.get(
            url,
            params={
                "key": api_key,
                "point": f"{lat},{lon}",
                "unit": "kmph"
            },
            timeout=15
        )

        response.raise_for_status()

        result = response.json()["flowSegmentData"]

        current_speed = result["currentSpeed"]
        free_flow_speed = result["freeFlowSpeed"]
        confidence = result["confidence"]
        road_closed = result.get("roadClosure", False)

        if road_closed:
            traffic_level = "High"
        elif free_flow_speed <= 0:
            traffic_level = "Unknown"
        else:
            speed_ratio = current_speed / free_flow_speed

            if speed_ratio <= 0.40:
                traffic_level = "High"
            elif speed_ratio <= 0.70:
                traffic_level = "Moderate"
            else:
                traffic_level = "Low"

        return jsonify({
            "status": "success",
            "traffic_level": traffic_level,
            "current_speed_kmph": current_speed,
            "free_flow_speed_kmph": free_flow_speed,
            "confidence": confidence,
            "road_closed": road_closed,
            "latitude": lat,
            "longitude": lon
        })

    except requests.RequestException as error:
        status_code = error.response.status_code if error.response is not None else None

        return jsonify({
            "status": "error",
            "message": "TomTom request failed.",
            "http_status": status_code
        }), 502

    except (KeyError, ValueError, TypeError):
        return jsonify({
            "status": "error",
            "message": "Unexpected traffic data returned by TomTom."
        }), 502


def _proxy_tomtom_tile(url_template, z, x, y):
    """Validate XYZ tile coordinates and proxy a PNG tile from TomTom."""
    try:
        z_int = int(z)
        x_int = int(x)
        y_int = int(y)
    except (TypeError, ValueError):
        return jsonify({
            "status": "error",
            "message": "Invalid tile coordinates."
        }), 400

    if not (0 <= z_int <= 22):
        return jsonify({
            "status": "error",
            "message": "Invalid zoom level."
        }), 400

    max_index = (1 << z_int) - 1
    if not (0 <= x_int <= max_index and 0 <= y_int <= max_index):
        return jsonify({
            "status": "error",
            "message": "Tile coordinates out of range for zoom level."
        }), 400

    primary_key = _clean_env("TOMTOM_MAP_API_KEY")
    fallback_key = _clean_env("TOMTOM_API_KEY")
    candidate_keys = []
    for key in (primary_key, fallback_key):
        if key and key not in candidate_keys:
            candidate_keys.append(key)
    if not candidate_keys:
        return jsonify({
            "status": "error",
            "message": "TomTom map API key is missing."
        }), 500

    url = url_template.format(z=z_int, x=x_int, y=y_int)
    last_status = None

    try:
        for index, key in enumerate(candidate_keys):
            tile_response = requests.get(
                url,
                params={"key": key, "tileSize": 256},
                timeout=15
            )
            if tile_response.status_code in (401, 403) and index + 1 < len(candidate_keys):
                last_status = tile_response.status_code
                continue

            tile_response.raise_for_status()

            return Response(
                tile_response.content,
                status=200,
                content_type="image/png"
            )

        return jsonify({
            "status": "error",
            "message": "TomTom tile request failed.",
            "http_status": last_status
        }), 502
    except requests.RequestException as error:
        status_code = error.response.status_code if error.response is not None else None
        return jsonify({
            "status": "error",
            "message": "TomTom tile request failed.",
            "http_status": status_code
        }), 502


@app.route("/api/map/tiles/<z>/<x>/<y>.png", methods=["GET"])
def map_tiles(z, x, y):
    """Proxy base map raster tiles from TomTom."""
    return _proxy_tomtom_tile(
        "https://api.tomtom.com/map/1/tile/basic/main/{z}/{x}/{y}.png",
        z,
        x,
        y
    )


@app.route("/api/map/traffic-tiles/<z>/<x>/<y>.png", methods=["GET"])
def traffic_tiles(z, x, y):
    """Proxy live traffic flow raster tiles from TomTom."""
    return _proxy_tomtom_tile(
        "https://api.tomtom.com/traffic/map/4/tile/flow/relative0/{z}/{x}/{y}.png",
        z,
        x,
        y
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
