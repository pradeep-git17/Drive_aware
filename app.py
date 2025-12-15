# app.py  -- Flask server using pre-generated audio files and per-box alerts (sequential)
import os
import time
import threading
from pathlib import Path
from io import BytesIO
from collections import deque

from flask import Flask, render_template, Response, jsonify, send_from_directory
import cv2
from ultralytics import YOLO
import numpy as np

# ----------------- CONFIG -----------------
MODEL_PATH = r"C:\Users\prade\runs\detect\train16\best (1).pt"  # set to your .pt

CONF_THRESHOLD = 0.6
INFERENCE_SIZE = 640    # model input size
TARGET_FPS = 6
JPEG_QUALITY = 80

# Put your pre-generated WAV files here (preferred)
# e.g. static/audio/stop.wav, static/audio/bicycle.wav, ...
AUDIO_DIR = Path("static") / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Cooldown in seconds for repeating the same class alert
COOLDOWN_SECONDS = 3.0

# How many audio items to return per /labels call (we use 1 for sequential playback)
MAX_AUDIO_PER_RESPONSE = 1

# Flask app
app = Flask(__name__, static_folder="static", template_folder="templates")

# ------ model load (once) ------
print("Loading YOLO model:", MODEL_PATH)
model = YOLO(MODEL_PATH)

# ------ shared state between threads ------
camera = None
camera_running = threading.Event()   # set() when running, clear() when stopped
latest_frame = None                  # bytes (JPEG)
latest_frame_lock = threading.Lock()

# last_detection: {"ts": float, "detections": [ {name, conf, box:[x1,y1,x2,y2]}, ... ] }
last_detection = {"ts": 0.0, "detections": []}
last_detection_lock = threading.Lock()

# audio queue & cooldown state
sound_queue = deque()      # queue of audio filenames (strings)
sound_queue_lock = threading.Lock()
last_spoken_time = {}      # dict class_name -> timestamp (float)
last_spoken_lock = threading.Lock()

# helper: update latest annotated frame and detection list
def update_latest(frame_bgr, detections_list):
    global latest_frame, last_detection
    ret, jpg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if ret:
        with latest_frame_lock:
            latest_frame = jpg.tobytes()
    with last_detection_lock:
        last_detection = {"ts": time.time(), "detections": detections_list}

# inference thread
def inference_loop(device_index=0):
    global camera
    target_delay = 1.0 / max(1, TARGET_FPS)
    print("Inference thread started (device_index=%s)" % device_index)
    while camera_running.is_set():
        if camera is None:
            time.sleep(0.01)
            continue
        ret, frame = camera.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        t0 = time.time()
        try:
            results = model(frame, imgsz=INFERENCE_SIZE)
        except Exception as e:
            print("Inference error:", e)
            time.sleep(0.02)
            continue

        annotated = results[0].plot()

        # collect per-box detections
        detections = []
        boxes = getattr(results[0], "boxes", None)
        if boxes is not None:
            for box in boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = results[0].names[cls]

                if conf >= CONF_THRESHOLD:
                    # try to get xyxy; fallback to xywh -> convert
                    try:
                        xyxy = box.xyxy[0].tolist()
                    except Exception:
                        try:
                            xywh = box.xywh[0].tolist()
                            cx, cy, w, h = xywh
                            x1 = int(cx - w / 2)
                            y1 = int(cy - h / 2)
                            x2 = int(cx + w / 2)
                            y2 = int(cy + h / 2)
                            xyxy = [x1, y1, x2, y2]
                        except Exception:
                            xyxy = [0, 0, 0, 0]

                    det = {"name": str(label), "conf": float(conf), "box": [int(x) for x in xyxy]}
                    detections.append(det)

        # enqueue audio for each detection if allowed by cooldown & not already queued
        with sound_queue_lock, last_spoken_lock:
            # For predictability, sort by confidence descending so highest confidence spoken first
            detections_sorted = sorted(detections, key=lambda d: d["conf"], reverse=True)
            for d in detections_sorted:
                cls_name = d["name"]
                wav_name = f"{cls_name}.wav"
                wav_path = AUDIO_DIR / wav_name
                if not wav_path.exists():
                    # no audio present for this class; skip
                    continue
                now = time.time()
                last_t = last_spoken_time.get(cls_name, 0.0)
                # If class is in cooldown, skip enqueueing; otherwise, enqueue if not already queued
                in_cooldown = (now - last_t) < COOLDOWN_SECONDS
                already_in_queue = wav_name in sound_queue
                if (not in_cooldown) and (not already_in_queue):
                    sound_queue.append(wav_name)
                    # update last_spoken_time immediately so repeated enqueue from subsequent frames won't duplicate
                    # (we intentionally mark last_spoken_time now to enforce cooldown across frames)
                    last_spoken_time[cls_name] = now

        # update shared latest frame & detections
        update_latest(annotated, detections)

        # maintain target fps
        elapsed = time.time() - t0
        sleep_for = target_delay - elapsed
        if sleep_for > 0:
            time.sleep(sleep_for)

    print("Inference thread stopping.")

# --------- Flask routes ----------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/start_camera")
def start_camera():
    global camera
    if camera_running.is_set():
        return jsonify({"status": "already_running"})
    # open camera
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        camera = None
        return jsonify({"status": "error", "detail": "camera_failed_to_open"})
    camera_running.set()
    t = threading.Thread(target=inference_loop, args=(0,), daemon=True)
    t.start()
    return jsonify({"status": "started"})

@app.route("/stop_camera")
def stop_camera():
    global camera
    if not camera_running.is_set():
        return jsonify({"status": "already_stopped"})
    camera_running.clear()
    time.sleep(0.15)
    if camera:
        try:
            camera.release()
        except Exception:
            pass
        camera = None
    return jsonify({"status": "stopped"})

# MJPEG stream of annotated frames
def mjpeg_generator():
    while camera_running.is_set():
        with latest_frame_lock:
            frame = latest_frame
        if frame is None:
            # placeholder black frame
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            ret, jpg = cv2.imencode(".jpg", black)
            frame_bytes = jpg.tobytes() if ret else b""
        else:
            frame_bytes = frame
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(max(1.0 / max(1, TARGET_FPS), 0.01))

    # final placeholder when stopped
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    ret, jpg = cv2.imencode(".jpg", black)
    if ret:
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")

@app.route("/video")
def video():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

# return last detection JSON and at most MAX_AUDIO_PER_RESPONSE audio files (URLs)
@app.route("/labels")
def labels():
    # copy detection snapshot
    with last_detection_lock:
        data = {
            "ts": last_detection.get("ts", 0.0),
            "detections": list(last_detection.get("detections", []))
        }

    # pop up to MAX_AUDIO_PER_RESPONSE items from sound_queue and return URLs
    audios = []
    with sound_queue_lock:
        for _ in range(MAX_AUDIO_PER_RESPONSE):
            if not sound_queue:
                break
            wav = sound_queue.popleft()
            # return URL path for client; audio endpoint serves file
            audios.append(f"/audio/{wav}")

    data["audio"] = audios  # list of audio URLs (0 or 1 by config)
    return jsonify(data)

# Serve audio files from AUDIO_DIR (or static/audio fallback)
@app.route("/audio/<path:filename>")
def audio_file(filename):
    filename = os.path.basename(filename)
    primary = AUDIO_DIR / filename
    if primary.exists():
        return send_from_directory(str(AUDIO_DIR.resolve()), filename)
    alt = Path("assets") / "audio"
    if (alt / filename).exists():
        return send_from_directory(str(alt.resolve()), filename)
    alt2 = Path("static") / "audio"
    if (alt2 / filename).exists():
        return send_from_directory(str(alt2.resolve()), filename)
    return ("", 404)

# cleanup
def cleanup():
    global camera
    camera_running.clear()
    try:
        if camera:
            camera.release()
    except Exception:
        pass

import atexit
atexit.register(cleanup)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
