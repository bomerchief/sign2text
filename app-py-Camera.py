from flask_socketio import SocketIO
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from flask import Flask, render_template, Response, request, jsonify
import os
import json
import time
import mediapipe as mp
from googletrans import Translator
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

translator = Translator()

# ---------------------------
# FLASK SETUP
# ---------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev_fallback_key')
socketio = SocketIO(app, cors_allowed_origins="*")
limiter = Limiter(get_remote_address, app=app, default_limits=[])

# ---------------------------
# GLOBAL VARIABLES
# ---------------------------
camera_active = False
latest_text = ""
camera_index = 0
latest_frame = None  # stores last processed frame with landmarks

# Stability system
prev_letter = ""
stable_count = 0
STABLE_THRESHOLD = 8
last_added = ""
last_added_time = 0
SAME_LETTER_DELAY = 3.0

# ---------------------------
# LOAD MODEL
# ---------------------------
MODEL_PATH = "asl_skeleton_model_best.keras"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ Model not found!")

model = load_model(MODEL_PATH, compile=False)
print("✅ Model Loaded")

# ---------------------------
# LOAD LABELS
# ---------------------------
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

labels_dict = {v: k for k, v in class_indices.items()}
print("✅ Labels Loaded")

# ---------------------------
# MEDIAPIPE SETUP
# ---------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------------------
# CAMERA
# ---------------------------
cap = None

# ---------------------------
# FUNCTION: LANDMARKS → IMAGE
# ---------------------------
def landmarks_to_image(hand_landmarks, img_size=96):
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    points = []
    for lm in hand_landmarks.landmark:
        x = int(lm.x * img_size)
        y = int(lm.y * img_size)
        points.append((x, y))

    for connection in mp.solutions.hands.HAND_CONNECTIONS:
        start_idx, end_idx = connection
        cv2.line(img, points[start_idx], points[end_idx], (255, 255, 255), 2)

    for x, y in points:
        cv2.circle(img, (x, y), 3, (255, 255, 255), -1)

    return img

# ---------------------------
# ROUTES
# ---------------------------
@app.route('/')
def index():
    return render_template('indexnew.html')

@app.route("/start_camera")
def start_camera():
    global cap
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        return "Cannot open webcam", 500
    return "Camera started"

@app.route("/stop_camera")
def stop_camera():
    global cap
    if cap:
        cap.release()
        cap = None
    return "Camera stopped"

@app.route("/snapshot", methods=["POST"])
def snapshot():
    global latest_frame
    if latest_frame is None:
        return jsonify({"ok": False, "error": "No frame available"}), 400
    folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "snapshots"))
    os.makedirs(folder, exist_ok=True)
    filename = f"snapshot_{int(time.time())}.png"
    filepath = os.path.join(folder, filename)
    if not filepath.startswith(folder):
        return jsonify({"ok": False, "error": "Invalid path"}), 400
    cv2.imwrite(filepath, latest_frame)
    return jsonify({"ok": True, "file": os.path.basename(filepath)})

@app.route("/flip_camera", methods=["POST"])
def flip_camera():
    global cap, camera_index
    data = request.get_json()
    idx = int(data.get("index", 0))
    camera_index = idx
    if cap:
        cap.release()
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        return jsonify({"ok": False}), 500
    return jsonify({"ok": True})

@app.route("/start_prediction")
def start_prediction():
    global camera_active
    camera_active = True
    return "Prediction started"

@app.route("/stop_prediction")
def stop_prediction():
    global camera_active
    camera_active = False
    return "Prediction stopped"

# ---------------------------
# TEXT ROUTES
# ---------------------------
@app.route('/send_text', methods=['POST'])
def receive_text():
    print("🚀 HIT SEND_TEXT")
    data = request.get_json()
    print("DATA:", data)
    global latest_text
    latest_text = data.get("text", "")
    return jsonify({"ok": True})

@app.route('/get_text')
def get_text():
    global latest_text
    temp = latest_text
    latest_text = ""
    return jsonify({"text": temp})

@app.route('/sync_text', methods=['POST'])
def sync_text():
    global latest_text
    latest_text = request.get_json().get("text", "")
    return jsonify({"ok": True})

@app.route('/translate', methods=['POST'])
@limiter.limit("5 per minute")
def translate_text():
    data = request.get_json()
    text = data.get("text", "").strip()
    target_lang = data.get("lang", "en")
    if not text:
        return jsonify({"translated": ""})
    try:
        result = translator.translate(text, dest=target_lang)
        return jsonify({"translated": result.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

ALLOWED_LANGS = {"en", "hi", "mr", "es", "fr", "de", "zh", "ja", "ko", "ar", "pt", "ru"}

@app.route('/tts_proxy')
def tts_proxy():
    import requests
    from flask import send_file
    import io
    text = request.args.get("text", "").strip()
    lang = request.args.get("lang", "en").strip()
    if not text:
        return "", 400
    if lang not in ALLOWED_LANGS:
        return "Invalid language", 400
    tts_url = "https://translate.google.com/translate_tts"
    params = {"ie": "UTF-8", "tl": lang, "client": "tw-ob", "q": text}
    try:
        resp = requests.get(tts_url, params=params, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        return send_file(io.BytesIO(resp.content), mimetype="audio/mpeg")
    except Exception as e:
        return str(e), 500

# ---------------------------
# FRAME GENERATOR
# ---------------------------
def generate_frames():
    global camera_active, latest_text, latest_frame
    global prev_letter, stable_count, last_added, last_added_time
    prev_time = time.time()

    while True:
        if not cap or not cap.isOpened():
            time.sleep(0.1)
            continue

        success, frame = cap.read()
        if not success:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)

        predicted_character = ""
        confidence = 0.0

        if camera_active:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:

                    img = landmarks_to_image(hand_landmarks, 96)
                    img = img / 255.0
                    img = np.expand_dims(img, axis=0)

                    prediction = model.predict(img, verbose=0)
                    predicted_class = int(np.argmax(prediction))
                    confidence = float(np.max(prediction))

                    if confidence > 0.85:
                        predicted_character = labels_dict[predicted_class]

                        if predicted_character == prev_letter:
                            stable_count += 1
                        else:
                            stable_count = 0

                        prev_letter = predicted_character

                        if stable_count >= STABLE_THRESHOLD:
                            now = time.time()
                            if predicted_character not in ["", "nothing"]:
                                if predicted_character != last_added or (now - last_added_time) >= SAME_LETTER_DELAY:
                                    latest_text += predicted_character
                                    last_added = predicted_character
                                    last_added_time = now
                            stable_count = 0
                    else:
                        stable_count = 0
                        predicted_character = ""

                    socketio.emit("prediction", {
                        "text": latest_text,
                        "current_letter": predicted_character,
                        "confidence": round(confidence * 100, 2),
                        "stable_count": stable_count,
                        "stable_threshold": STABLE_THRESHOLD
                    })

                    # Draw landmarks BEFORE saving to latest_frame
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

        # Store processed frame (with landmarks) for snapshot
        latest_frame = frame.copy()

        # FPS calculation
        current_time = time.time()
        fps = 1.0 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time
        socketio.emit("fps", {"fps": round(fps, 1)})

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               frame_bytes +
               b"\r\n")

# ---------------------------
# VIDEO ROUTE
# ---------------------------
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ---------------------------
# RUN
# ---------------------------
if __name__ == '__main__':
    try:
        socketio.run(app, host="0.0.0.0", port=5001, debug=False)
    finally:
        if cap:
            cap.release()
        cv2.destroyAllWindows()
