# streamlit_app.py
import streamlit as st
import cv2
from ultralytics import YOLO
import threading
import queue
import time
import pyttsx3
import numpy as np
import os
import base64
from pathlib import Path

# ----------------- CONFIG -----------------
MODEL_PATH = r"C:\Users\prade\runs\detect\train16\best (1).pt"  # update if different
CONF_THRESHOLD = 0.6
INFERENCE_SIZE = 384
TARGET_FPS = 6
JPEG_QUALITY = 70
AUDIO_FOLDER = Path("assets/audio")
AUDIO_FOLDER.mkdir(parents=True, exist_ok=True)
# ------------------------------------------

# Simple credential (change or load from env)
USERNAME = os.environ.get("TS_USER", "admin")
PASSWORD = os.environ.get("TS_PASS", "password123")

st.set_page_config(page_title="Traffic Sign Detection", layout="centered")

# ------ load model (cached) ------
@st.cache_resource(show_spinner=False)
def load_model(path):
    return YOLO(path)

model = load_model(MODEL_PATH)

# ------ custom messages (all classes) ------
custom_messages = {
    'bicycle': "Bicycle warning ahead. Stay alert.",
    'bus_stop': "Bus stop detected. Watch for passengers.",
    'children': "Children crossing ahead. Slow down.",
    'crosswalk': "Pedestrian crosswalk ahead. Drive carefully.",
    'do_not_enter': "Do not enter this road.",
    'do_not_turn_left': "Left turn is not allowed here.",
    'do_not_turn_right': "Right turn is not allowed here.",
    'do_not_u_turn': "U-turn is not allowed.",
    'give_way': "Give way ahead. Slow down.",
    'left_lane_enter': "Left lane merging ahead.",
    'left_right_lane': "Left and right lane merging ahead.",
    'left_sharp_curve': "Sharp left curve ahead.",
    'left_turn': "Left turn ahead.",
    'light_green': "Green signal ahead. You may proceed.",
    'light_red': "Red signal ahead. Please stop.",
    'light_traffic': "Traffic light ahead.",
    'light_yellow': "Yellow signal ahead. Prepare to stop.",
    'no_overtaking': "No overtaking allowed.",
    'no_overtaking_truck': "Trucks are not allowed to overtake.",
    'no_parking': "Parking is not allowed here.",
    'no_passing': "No passing zone.",
    'no_stop': "Stopping is not allowed.",
    'no_waiting': "Waiting is not allowed here.",
    'parking': "Parking zone detected.",
    'railway_crossing': "Railway crossing ahead. Be cautious.",
    'refueling': "Fuel station ahead.",
    'right_sharp_curve': "Sharp right curve ahead.",
    'right_turn': "Right turn ahead.",
    'road_main': "Main road ahead.",
    'road_rough': "Rough road ahead. Drive carefully.",
    'road_slippery': "Slippery road. Drive slowly.",
    'road_work': "Road work ahead. Expect delays.",
    'rough_road': "Rough road ahead.",
    'round_about': "Roundabout ahead. Slow down.",
    'snow_warning': "Snow warning. Drive with caution.",
    'speed_limit_100': "Speed limit is one hundred.",
    'speed_limit_120': "Speed limit is one twenty.",
    'speed_limit_20': "Speed limit is twenty.",
    'speed_limit_30': "Speed limit is thirty.",
    'speed_limit_40': "Speed limit is forty.",
    'speed_limit_50': "Speed limit is fifty.",
    'speed_limit_60': "Speed limit is sixty.",
    'speed_limit_70': "Speed limit is seventy.",
    'speed_limit_80': "Speed limit is eighty.",
    'stop': "Stop sign detected. Please halt your vehicle.",
    't_intersection_l': "T intersection to the left ahead.",
    'truck': "Truck zone ahead. Drive carefully.",
    'u_turn': "U-turn allowed here.",
    'warning': "Warning sign detected. Be cautious."
}

# -------------------------------------------------------
# 1) Pre-generate WAV audio for all messages at startup
#    and cache bytes in `audio_cache` dictionary.
# -------------------------------------------------------
audio_cache = {}  # label -> bytes (wav)
def generate_all_wavs(cache: dict):
    """
    Use pyttsx3 to save each custom message to WAV file (if not exists)
    and read bytes into cache. This avoids runtime latency.
    """
    engine = pyttsx3.init()
    # choose a male-sounding voice if available
    voices = engine.getProperty("voices")
    for v in voices:
        n = v.name.lower()
        if "male" in n or "david" in n or "ravi" in n:
            engine.setProperty("voice", v.id)
            break
    engine.setProperty("rate", 160)

    # queue save_to_file calls for all messages that don't exist
    need_run = False
    for label, msg in custom_messages.items():
        wav_path = AUDIO_FOLDER / f"{label}.wav"
        if not wav_path.exists():
            # queue file save
            engine.save_to_file(msg, str(wav_path))
            need_run = True

    if need_run:
        # create files
        engine.runAndWait()

    # Now read bytes for all labels
    for label, msg in custom_messages.items():
        wav_path = AUDIO_FOLDER / f"{label}.wav"
        if wav_path.exists():
            with open(wav_path, "rb") as f:
                cache[label] = f.read()
        else:
            # fallback: if file missing, synthesize on-the-fly (rare)
            try:
                tmp = AUDIO_FOLDER / f"tmp_{label}.wav"
                engine.save_to_file(msg, str(tmp))
                engine.runAndWait()
                with open(tmp, "rb") as f:
                    cache[label] = f.read()
                tmp.unlink(missing_ok=True)
            except Exception as e:
                print(f"[Audio] failed to generate for {label}: {e}")
                cache[label] = None

# generate audio cache at startup (blocking once)
generate_all_wavs(audio_cache)
print(f"[Audio] pre-generated {len(audio_cache)} audio files")

# -------------------------------------------------------
# 2) Background capture+inference thread enqueues every detection
#    into an audio queue (no combining). The UI will stream queued
#    audio bytes to the client and autoplay them.
# -------------------------------------------------------
audio_queue = []
audio_queue_lock = threading.Lock()  # protect audio_queue list

# camera + thread state
camera = None
camera_running = False
latest_frame = None
latest_frame_lock = threading.Lock()
latest_labels = "Camera stopped"
latest_labels_lock = threading.Lock()

def capture_and_infer():
    global camera, camera_running, latest_frame, latest_labels
    target_delay = 1.0 / max(1, TARGET_FPS)
    while camera_running:
        ret, frame = camera.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        start_t = time.time()

        try:
            results = model(frame, imgsz=INFERENCE_SIZE)
        except Exception as e:
            print("[Inference error]", e)
            time.sleep(0.01)
            continue

        annotated = results[0].plot()

        # collect ALL detections (per bounding box) with conf >= threshold
        boxes = getattr(results[0], "boxes", None)
        detected_labels_ordered = []
        if boxes is not None:
            for box in boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = results[0].names[cls]
                if conf >= CONF_THRESHOLD:
                    detected_labels_ordered.append((label, conf))

        # Enqueue audio for EVERY detection (per bbox)
        if detected_labels_ordered:
            with audio_queue_lock:
                for label, conf in detected_labels_ordered:
                    # push label to queue; client will play it in FIFO order
                    audio_queue.append(label)

        # prepare readable labels (unique, sorted by confidence)
        unique = []
        seen = set()
        for label, conf in sorted(detected_labels_ordered, key=lambda x: x[1], reverse=True):
            if label not in seen:
                seen.add(label)
                unique.append(label)

        # update shared vars
        with latest_labels_lock:
            latest_labels = ", ".join(unique) if unique else "No sign detected"

        # encode annotated frame to JPEG
        ret2, jpg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ret2:
            with latest_frame_lock:
                latest_frame = jpg.tobytes()

        elapsed = time.time() - start_t
        to_sleep = target_delay - elapsed
        if to_sleep > 0:
            time.sleep(to_sleep)

# -----------------------
# Helper: create HTML <audio> tag with base64 data and autoplay
# -----------------------
def audio_tag_from_bytes(wav_bytes: bytes, element_id: str = "audio"):
    """
    Return an HTML audio tag string that embeds wav_bytes as a data URL
    and auto-plays once added to the page. We add `controls` in case user wants to replay.
    """
    if wav_bytes is None:
        return ""
    b64 = base64.b64encode(wav_bytes).decode("utf-8")
    data_url = f"data:audio/wav;base64,{b64}"
    # unique id helps replace the element
    html = (
        f'<audio id="{element_id}" src="{data_url}" autoplay="true" controls preload="auto"></audio>'
        # Note: some browsers block autoplay with sound until user interaction; login button click or start button helps satisfy that.
    )
    return html

# -----------------------
# STREAMLIT UI: login + detection
# -----------------------
def login_form():
    st.title("Traffic Sign Detection — Login")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")
        if submitted:
            if username == USERNAME and password == PASSWORD:
                st.session_state["authenticated"] = True
                # rerun the app now that user is authenticated
                st.rerun()
            else:
                st.error("Invalid credentials")

def detection_page():
    global camera, camera_running, CONF_THRESHOLD, TARGET_FPS
    st.title("Traffic Sign Detection")
    col1, col2 = st.columns([3,1])

    with col1:
        img_placeholder = st.empty()
    with col2:
        st.markdown("### Controls")
        if "camera_running" not in st.session_state:
            st.session_state["camera_running"] = False

        start_btn = st.button("Start Camera")
        stop_btn  = st.button("Stop Camera")
        st.write("---")
        st.markdown("**Detected:**")
        label_placeholder = st.empty()
        st.write("")
        st.markdown("**Settings**")
        # sliders default to current global vars
        conf = st.slider("Confidence threshold", 0.1, 0.99, float(CONF_THRESHOLD), 0.05)
        fps = st.slider("Inference FPS", 1, 15, int(TARGET_FPS))
        # update globals
        CONF_THRESHOLD = conf
        TARGET_FPS = fps

    # Start / Stop handling
    if start_btn and not st.session_state["camera_running"]:
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera_running = True
        st.session_state["camera_running"] = True
        t = threading.Thread(target=capture_and_infer, daemon=True)
        t.start()

    if stop_btn and st.session_state.get("camera_running", False):
        camera_running = False
        st.session_state["camera_running"] = False
        if camera:
            camera.release()

    # audio placeholder - we'll replace this with the next queued audio element
    audio_placeholder = st.empty()

    # main UI loop: show frames, labels and play pending audios (one-by-one)
    while st.session_state.get("camera_running", False):
        # show frame
        with latest_frame_lock:
            frame = latest_frame
        if frame is not None:
            # streamlit expects either numpy or bytes: here bytes are JPEG encoded BGR
            try:
                # try direct bytes display with channels BGR
                img_placeholder.image(frame, channels="BGR")
            except Exception:
                # fallback: decode and convert to RGB
                np_img = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
                img_placeholder.image(np_img[:, :, ::-1])
        else:
            img_placeholder.text("Waiting for frames...")

        # show labels
        with latest_labels_lock:
            labels_text = latest_labels
        label_placeholder.text(labels_text)

        # Play pending audio items (if any). We'll pop and autoplay each.
        next_label = None
        with audio_queue_lock:
            if audio_queue:
                next_label = audio_queue.pop(0)

        if next_label:
            wav_bytes = audio_cache.get(next_label)
            if wav_bytes:
                # create an HTML audio tag that autoplays
                html = audio_tag_from_bytes(wav_bytes, element_id=f"audio_{time.time()}")
                # Inject HTML into Streamlit; allow unsafe html
                audio_placeholder.markdown(html, unsafe_allow_html=True)
            else:
                # no cached audio; fallback to showing text or using st.audio
                try:
                    st.audio(audio_cache.get(next_label), format="audio/wav")
                except Exception:
                    print(f"[Audio] missing for {next_label}")

        # small sleep for responsiveness and to avoid busy-looping
        time.sleep(0.08)

    # camera stopped: show placeholder
    if not st.session_state.get("camera_running", False):
        img_placeholder.image(np.zeros((480,640,3), dtype=np.uint8), channels="BGR")
        label_placeholder.text("Camera stopped")
        audio_placeholder.empty()

# ---------- main ----------
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    login_form()
else:
    detection_page()

# cleanup on exit
def _cleanup():
    global camera_running, camera
    camera_running = False
    try:
        # nothing to close in pyttsx3 (we pre-generated audio)
        pass
    except Exception:
        pass
    try:
        if camera:
            camera.release()
    except Exception:
        pass

import atexit
atexit.register(_cleanup)
