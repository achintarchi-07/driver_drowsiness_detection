# detector.py
import cv2
import numpy as np
from scipy.spatial import distance as dist
import mediapipe as mp
mp_face_mesh_module = mp.solutions.face_mesh
from collections import deque
import time
import csv
import os

# ── Config ───────────────────────────────────────
EAR_THRESHOLD   = 0.25
FRAME_THRESHOLD = 48
MAR_THRESHOLD   = 0.6
YAWN_FRAMES     = 60
PITCH_THRESHOLD = -10
YAW_THRESHOLD   = 25
PERCLOS_WINDOW  = 900
W_EAR, W_PERCLOS, W_YAWN, W_HEAD = 0.40, 0.30, 0.20, 0.10
EMA_ALPHA       = 0.15

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH     = [61, 291, 39, 181, 0, 17]
NOSE_TIP, CHIN = 1, 152
LEFT_EYE_OUT, RIGHT_EYE_OUT = 263, 33
LEFT_MOUTH, RIGHT_MOUTH = 287, 57


class DrowsinessDetector:
    def __init__(self):
        # Initialised inside the detection thread so XNNPACK thread pool
        # is created in the correct OS thread context (avoids Windows GIL freeze)
        self.face_mesh = mp_face_mesh_module.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.perclos_window = deque(maxlen=PERCLOS_WINDOW)
        self.frame_counter  = 0
        self.yawn_counter   = 0
        self.yawn_total     = 0
        self.smooth_score   = 0.0
        self.start_time     = time.time()

        os.makedirs("logs", exist_ok=True)
        self.log_path = "logs/alerts.csv"
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp", "event", "score",
                     "ear", "mar", "perclos", "pitch", "yaw"]
                )

    # ── Signal calculations ───────────────────────
    def _ear(self, lm, indices, w, h):
        pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]
        A = dist.euclidean(pts[1], pts[5])
        B = dist.euclidean(pts[2], pts[4])
        C = dist.euclidean(pts[0], pts[3])
        return (A + B) / (2.0 * C + 1e-6), pts

    def _mar(self, lm, w, h):
        pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in MOUTH]
        A = dist.euclidean(pts[2], pts[3])
        B = dist.euclidean(pts[4], pts[5])
        C = dist.euclidean(pts[0], pts[1])
        return (A + B) / (2.0 * C + 1e-6), pts

    def _head_pose(self, lm, w, h):
        face_3d = np.array([
            [ 0.0,   0.0,   0.0 ],
            [ 0.0,  -63.6, -12.5],
            [-43.3,  32.7, -26.0],
            [ 43.3,  32.7, -26.0],
            [-28.9, -28.9, -24.1],
            [ 28.9, -28.9, -24.1]
        ], dtype=np.float64)
        face_2d = np.array([
            [lm[NOSE_TIP].x * w,      lm[NOSE_TIP].y * h     ],
            [lm[CHIN].x * w,           lm[CHIN].y * h          ],
            [lm[LEFT_EYE_OUT].x * w,  lm[LEFT_EYE_OUT].y * h ],
            [lm[RIGHT_EYE_OUT].x * w, lm[RIGHT_EYE_OUT].y * h],
            [lm[LEFT_MOUTH].x * w,    lm[LEFT_MOUTH].y * h   ],
            [lm[RIGHT_MOUTH].x * w,   lm[RIGHT_MOUTH].y * h  ],
        ], dtype=np.float64)
        focal = float(w)
        cam   = np.array([[focal, 0, w/2],
                           [0, focal, h/2],
                           [0,     0,   1]], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(
            face_3d, face_2d, cam, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return 0.0, 0.0, 0.0
        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)
        return float(angles[0]), float(angles[1]), float(angles[2])

    def _compute_score(self, ear, perclos, mar, yawn_total, pitch, yaw, fc):
        if ear >= EAR_THRESHOLD:
            ear_s = 0.0
        else:
            ear_s = np.clip(((EAR_THRESHOLD - ear) / EAR_THRESHOLD) * 100, 0, 100)
        if fc >= FRAME_THRESHOLD:
            ear_s = min(100.0, ear_s + 40.0)

        perclos_s = np.clip((perclos / 50.0) * 100, 0, 100)

        yawn_s = np.clip(yawn_total * 30, 0, 90)
        if mar >= MAR_THRESHOLD:
            yawn_s = min(100.0, yawn_s + 50.0)

        head_s = 0.0
        if pitch < PITCH_THRESHOLD:
            head_s += np.clip(abs(pitch - PITCH_THRESHOLD) * 5, 0, 70)
        if abs(yaw) > YAW_THRESHOLD:
            head_s += np.clip((abs(yaw) - YAW_THRESHOLD) * 2, 0, 30)
        head_s = np.clip(head_s, 0, 100)

        final = (W_EAR * ear_s + W_PERCLOS * perclos_s +
                 W_YAWN * yawn_s + W_HEAD * head_s)
        return float(final), float(ear_s), float(perclos_s), float(yawn_s), float(head_s)

    def _log_event(self, event, score, ear, mar, perclos, pitch, yaw):
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                event, f"{score:.1f}", f"{ear:.3f}",
                f"{mar:.3f}", f"{perclos:.1f}",
                f"{pitch:.1f}", f"{yaw:.1f}"
            ])

    def _get_level(self, score):
        if score < 30: return "SAFE"
        if score < 60: return "WARNING"
        if score < 80: return "DANGER"
        return "CRITICAL"

    # ── Main entry point ─────────────────────────
    def process_frame(self, frame):
        """
        Accepts a BGR frame from OpenCV.
        Must be called from a single dedicated thread (detection_thread in app.py).
        """
        h, w = frame.shape[:2]

        # Convert BGR→RGB for MediaPipe
        # Mark non-writeable: MediaPipe won't try to hold the buffer reference
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        res = self.face_mesh.process(rgb)

        # Restore so OpenCV can reuse memory safely
        rgb.flags.writeable = True

        # ── Default: no face ─────────────────────
        if not res.multi_face_landmarks:
            cv2.putText(frame, "No face detected",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (100, 100, 100), 2)
            return frame, {
                "score": 0, "level": "NO FACE",
                "ear": 0.0, "mar": 0.0, "perclos": 0.0,
                "pitch": 0.0, "yaw": 0.0,
                "yawn_total": self.yawn_total,
                "session_time": int(time.time() - self.start_time),
                "ear_s": 0.0, "perclos_s": 0.0,
                "yawn_s": 0.0, "head_s": 0.0,
                "face_detected": False
            }

        lm = res.multi_face_landmarks[0].landmark

        # ── Compute signals ───────────────────────
        le, lpts = self._ear(lm, LEFT_EYE,  w, h)
        re, rpts = self._ear(lm, RIGHT_EYE, w, h)
        ear       = (le + re) / 2.0
        mar, mpts = self._mar(lm, w, h)
        pitch, yaw, _ = self._head_pose(lm, w, h)

        self.perclos_window.append(1 if ear < EAR_THRESHOLD else 0)
        perclos = (sum(self.perclos_window) /
                   max(len(self.perclos_window), 1)) * 100.0

        self.frame_counter = (self.frame_counter + 1) if ear < EAR_THRESHOLD else 0

        new_yawn = False
        if mar >= MAR_THRESHOLD:
            self.yawn_counter += 1
            if self.yawn_counter == YAWN_FRAMES:
                self.yawn_total += 1
                new_yawn = True
        else:
            self.yawn_counter = 0

        raw, ear_s, perclos_s, yawn_s, head_s = self._compute_score(
            ear, perclos, mar, self.yawn_total, pitch, yaw, self.frame_counter
        )
        self.smooth_score = EMA_ALPHA * raw + (1.0 - EMA_ALPHA) * self.smooth_score
        level = self._get_level(self.smooth_score)

        # ── Log events ───────────────────────────
        if self.frame_counter == FRAME_THRESHOLD:
            self._log_event("DROWSY_EYES", self.smooth_score,
                            ear, mar, perclos, pitch, yaw)
        if new_yawn:
            self._log_event("YAWN", self.smooth_score,
                            ear, mar, perclos, pitch, yaw)
        if self.smooth_score >= 80 and self.frame_counter % 90 == 0:
            self._log_event("CRITICAL", self.smooth_score,
                            ear, mar, perclos, pitch, yaw)

        # ── Annotate frame ───────────────────────
        eye_c   = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
        mouth_c = (0, 0, 255) if mar >= MAR_THRESHOLD  else (0, 200, 100)
        cv2.polylines(frame, [np.array(lpts)], True, eye_c,   1)
        cv2.polylines(frame, [np.array(rpts)], True, eye_c,   1)
        cv2.polylines(frame, [np.array(mpts)], True, mouth_c, 1)

        sc = self.smooth_score
        score_color = (0, 200, 0) if sc < 30 else \
                      (0, 140, 255) if sc < 60 else \
                      (0, 0, 255)
        cv2.putText(frame, f"{int(sc)} {level}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, score_color, 2)

        return frame, {
            "score":        round(self.smooth_score, 1),
            "level":        level,
            "ear":          round(ear,     3),
            "mar":          round(mar,     3),
            "perclos":      round(perclos, 1),
            "pitch":        round(pitch,   1),
            "yaw":          round(yaw,     1),
            "yawn_total":   self.yawn_total,
            "session_time": int(time.time() - self.start_time),
            "ear_s":        round(ear_s,     1),
            "perclos_s":    round(perclos_s, 1),
            "yawn_s":       round(yawn_s,    1),
            "head_s":       round(head_s,    1),
            "face_detected": True,
        }