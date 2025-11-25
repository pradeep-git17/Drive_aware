from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import pyttsx3
import threading
import queue
import time
import atexit

app = Flask(__name__)

# Load YOLO Model
MODEL_PATH = r"C:\Users\prade\runs\detect\train16\best (1).pt"
model = YOLO(MODEL_PATH)

camera = None
camera_running = False

# CUSTOM MESSAGES FOR EACH CLASS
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


# ========= TTS ENGINE =========
tts_queue = queue.Queue(maxsize=5)
tts_engine = pyttsx3.init()

# select male voice
voices = tts_engine.getProperty("voices")
for v in voices:
    if "male" in v.name.lower() or "david" in v.name.lower():
        tts_engine.setProperty("voice", v.id)
tts_engine.setProperty("rate", 160)

def tts_worker():
    while True:
        message = tts_queue.get()
        if message is None:
            break
        try:
            tts_engine.say(message)
            tts_engine.runAndWait()
        except Exception as e:
            print("TTS error:", e)
        tts_queue.task_done()

tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

def speak(msg):
    """speak only if queue not full"""
    if not tts_queue.full():
        tts_queue.put(msg)

# ========= YOLO FRAME GENERATOR =========

last_result = "Camera stopped"

def generate_frames():
    global camera, camera_running, last_result

    while camera_running:
        success, frame = camera.read()
        if not success:
            continue

        results = model(frame)

        annotated = results[0].plot()

        detected_labels = []

        boxes = results[0].boxes
        if boxes is not None:
            for box in boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = results[0].names[cls]

                # speak only if confidence > 0.6
                if conf >= 0.5:
                    detected_labels.append(label)

                    # custom message or default
                    speak_msg = custom_messages.get(label, f"{label} detected.")
                    speak(speak_msg)

        # update last result for webpage
        if detected_labels:
            last_result = ", ".join(detected_labels)
        else:
            last_result = "No sign detected"

        ret, buffer = cv2.imencode(".jpg", annotated)
        frame = buffer.tobytes()

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               frame + b"\r\n")


# ========= FLASK ROUTES ==========

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/start_camera")
def start_camera():
    global camera, camera_running
    if not camera_running:
        camera = cv2.VideoCapture(0)
        camera_running = True
    return jsonify({"status": "started"})


@app.route("/stop_camera")
def stop_camera():
    global camera, camera_running
    camera_running = False
    if camera:
        camera.release()
    return jsonify({"status": "stopped"})


@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/labels")
def labels():
    return jsonify({"detected": last_result})


# Cleanup
def cleanup():
    global camera_running
    camera_running = False
    if camera:
        camera.release()
    tts_queue.put(None)

atexit.register(cleanup)

if __name__ == "__main__":
    app.run(debug=True)
