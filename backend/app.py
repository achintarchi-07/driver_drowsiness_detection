# app.py — Windows-safe, 3-thread architecture
#
# Thread layout (fixes XNNPACK/GIL deadlock on Windows):
#
#   [T1 camera_thread]  cap.read() only — no detection
#         ↓  raw BGR frame via frame_queue
#   [T2 detection_thread]  MediaPipe + scoring — owns the detector 100%
#         ↓  (annotated jpeg b64, stats dict) via result_queue
#   [T3 Flask SSE]  reads result_queue → streams to browser
#
# Why this works: MediaPipe's XNNPACK delegate on Windows spins up its own
# internal thread pool. When process_frame() is called from a thread that
# also holds the GIL intermittently (e.g. mixed with cap.read()), XNNPACK's
# worker threads stall waiting for the GIL → freeze after frame 1.
# Giving MediaPipe its own dedicated thread (T2) means it never competes.

import cv2
import base64
import time
import numpy as np
import csv
import os
import threading
import queue
import json
import traceback
from flask import Flask, render_template, jsonify, Response
from backend.detector import DrowsinessDetector

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# ── Camera ───────────────────────────────────────
print("Opening camera...")
cap = None
for _idx in [0, 1, 2]:
    _c = cv2.VideoCapture(_idx, cv2.CAP_DSHOW)   # CAP_DSHOW = faster init on Windows
    if _c.isOpened():
        cap = _c
        print(f"✓ Camera opened at index {_idx}")
        break
    _c.release()

if cap is None:
    print("✗ No camera found. Check USB connection and privacy settings.")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_BUFFERSIZE,    1)    # never serve stale frames
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS,          15)

# ── Queues (maxsize=1 = always latest, never backlog) ────────────────
frame_queue  = queue.Queue(maxsize=1)   # raw BGR frames  (cam → detector)
result_queue = queue.Queue(maxsize=1)   # (jpeg_b64, stats) (detector → SSE)

# ── Shared state for SSE ─────────────────────────
latest = {"frame": None, "stats": None}
latest_lock = threading.Lock()

# ── Blank frame helper ────────────────────────────
def _blank_frame(msg="Initialising..."):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    tw, _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0], None
    x = max(10, (640 - tw) // 2)
    cv2.putText(img, msg, (x, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 70, 70), 2)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return base64.b64encode(buf).decode("utf-8")

def _blank_stats(level="NO CAMERA"):
    return {
        "score": 0, "level": level,
        "ear": 0.0, "mar": 0.0, "perclos": 0.0,
        "pitch": 0.0, "yaw": 0.0,
        "yawn_total": 0, "session_time": 0,
        "ear_s": 0.0, "perclos_s": 0.0,
        "yawn_s": 0.0, "head_s": 0.0,
        "face_detected": False
    }

# ────────────────────────────────────────────────────────────────────
# T1 — Camera thread: ONLY reads frames, puts into frame_queue
# ────────────────────────────────────────────────────────────────────
def camera_thread():
    print("✓ Camera thread started")
    fail = 0
    while True:
        if not cap.isOpened():
            time.sleep(0.5)
            continue

        ret, frame = cap.read()
        if not ret or frame is None:
            fail += 1
            if fail == 1:
                print("⚠ Camera read failed")
            time.sleep(0.05)
            continue
        fail = 0

        # Drop old frame if detector hasn't consumed it yet (always latest)
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass
        frame_queue.put(frame)

        time.sleep(0.033)   # ~30 fps cap → detector will process at its own pace

# ────────────────────────────────────────────────────────────────────
# T2 — Detection thread: owns MediaPipe 100%, no other thread touches it
# ────────────────────────────────────────────────────────────────────
def detection_thread():
    print("Loading detector...")
    # Instantiate detector HERE, inside its own thread, so XNNPACK's internal
    # threads are created in the same OS thread context — avoids GIL contention
    detector = DrowsinessDetector()
    print("✓ Detector ready — detection thread running")

    while True:
        try:
            frame = frame_queue.get(timeout=1.0)
        except queue.Empty:
            # No frame yet — push a blank so the browser isn't stuck
            with latest_lock:
                if latest["frame"] is None:
                    latest["frame"] = _blank_frame("Waiting for camera...")
                    latest["stats"] = _blank_stats("NO FACE")
            continue

        try:
            annotated, stats = detector.process_frame(frame)

            _, buf = cv2.imencode(".jpg", annotated,
                                  [cv2.IMWRITE_JPEG_QUALITY, 72])
            jpeg_b64 = base64.b64encode(buf).decode("utf-8")

            with latest_lock:
                latest["frame"] = jpeg_b64
                latest["stats"] = stats

        except Exception:
            print("Detection error:")
            traceback.print_exc()

# ────────────────────────────────────────────────────────────────────
# Start background threads
# ────────────────────────────────────────────────────────────────────
threading.Thread(target=camera_thread,    daemon=True).start()
threading.Thread(target=detection_thread, daemon=True).start()

# ── Flask routes ─────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/stream")
def stream():
    def generate():
        while True:
            try:
                with latest_lock:
                    frame = latest["frame"]
                    stats = latest["stats"]

                if frame and stats:
                    payload = json.dumps(
                        {"frame": frame, "stats": stats},
                        default=lambda o: (
                            int(o)   if isinstance(o, np.integer)  else
                            float(o) if isinstance(o, np.floating) else
                            str(o)
                        )
                    )
                    yield f"data: {payload}\n\n"
                else:
                    yield "data: {}\n\n"

            except Exception:
                traceback.print_exc()

            time.sleep(0.10)   # 10 fps to browser is plenty for a dashboard

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

@app.route("/snapshot")
def snapshot():
    with latest_lock:
        return jsonify({"frame": latest["frame"], "stats": latest["stats"]})

@app.route("/logs")
def get_logs():
    logs = []
    if os.path.exists("logs/alerts.csv"):
        with open("logs/alerts.csv", "r") as f:
            logs = list(csv.DictReader(f))[-50:][::-1]
    return jsonify(logs)

@app.route("/health")
def health():
    with latest_lock:
        has_data = latest["frame"] is not None
    return jsonify({"status": "running", "camera": cap.isOpened(), "data": has_data})

if __name__ == "__main__":
    os.makedirs("logs",      exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    os.makedirs("static",    exist_ok=True)
    print("=" * 50)
    print("  Driver Drowsiness Monitor")
    print("  Open: http://127.0.0.1:9000")
    print("=" * 50)
    app.run(host="127.0.0.1", port=9000, debug=False, threaded=True)