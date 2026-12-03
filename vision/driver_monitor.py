"""
Driver Fatigue & Distraction Safety Monitor
Combined Driver Engine with Head Pose, Road Attention & Mobile Phone Detection

Performs simultaneous real-time driver state monitoring using a single webcam
stream and a single MediaPipe FaceLandmarker instance per frame.

Metrics:
    - Eye Aspect Ratio (EAR) for both eyes (Soukupova & Cech)
    - Mouth Aspect Ratio (MAR) for mouth opening
    - Head pose orientation (Yaw, Pitch, Roll) with neutral calibration
    - Road attention tracking and continuous look-away alerts
    - Mobile phone presence detection (YOLOv8)
    - Multi-factor independent state machines for drowsiness, yawning, gaze distraction & phone use

Disclaimer:
This prototype is an educational and coursework demonstration. It is NOT
certified automotive safety or medical monitoring equipment. Thresholds require
individual testing and calibration.

Controls:
    Press 'q' in the video window to quit and release the webcam.
"""

import sys
import os
import time
import argparse
import urllib.request
from typing import Optional, Dict, Any, List
import numpy as np
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_FACE_MODEL = MODELS_DIR / "face_landmarker.task"
DEFAULT_PHONE_MODEL = MODELS_DIR / "yolov8n.pt"

try:
    from vision.head_pose import (
        estimate_head_pose,
        classify_head_direction,
        draw_head_pose_info,
        HeadPoseCalibrator,
    )
except ImportError:
    try:
        from head_pose import (
            estimate_head_pose,
            classify_head_direction,
            draw_head_pose_info,
            HeadPoseCalibrator,
        )
    except ImportError:
        estimate_head_pose = None
        classify_head_direction = None
        draw_head_pose_info = None
        HeadPoseCalibrator = None

try:
    from vision.phone_detector import (
        PhoneDetector,
        draw_phone_detection,
    )
except ImportError:
    try:
        from phone_detector import (
            PhoneDetector,
            draw_phone_detection,
        )
    except ImportError:
        PhoneDetector = None
        draw_phone_detection = None

# =====================================================================
# Landmark Indices (MediaPipe Face Mesh)
# =====================================================================

# Right Eye (Subject's right / viewer's left side):
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

# Left Eye (Subject's left / viewer's right side):
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Full eye contour loops for visualization
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# Mouth Landmarks for MAR
MOUTH_CORNER_LEFT = 61      # Subject's right / viewer's left
MOUTH_CORNER_RIGHT = 291   # Subject's left / viewer's right
UPPER_LIP_CENTER = 13
LOWER_LIP_CENTER = 14
UPPER_LIP_LEFT = 81
LOWER_LIP_LEFT = 178
UPPER_LIP_RIGHT = 311
LOWER_LIP_RIGHT = 402

KEY_MOUTH_INDICES = [
    MOUTH_CORNER_LEFT, MOUTH_CORNER_RIGHT,
    UPPER_LIP_CENTER, LOWER_LIP_CENTER,
    UPPER_LIP_LEFT, LOWER_LIP_LEFT,
    UPPER_LIP_RIGHT, LOWER_LIP_RIGHT
]


# =====================================================================
# Model Management & Landmarker Initialization
# =====================================================================

def ensure_model_asset(model_path=None) -> Optional[str]:
    """
    Resolve the MediaPipe model using an absolute path.
    Download only if the model is genuinely missing.
    """
    if model_path is None:
        model_path = DEFAULT_FACE_MODEL

    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    model_path = model_path.resolve()

    if model_path.is_file():
        print(f"[OK] Face model found: {model_path}")
        return str(model_path)

    print(f"[ERROR] Face model not found: {model_path}")

    model_path.parent.mkdir(parents=True, exist_ok=True)

    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/"
        "face_landmarker.task"
    )

    try:
        print(f"[*] Downloading model to {model_path}")
        urllib.request.urlretrieve(url, str(model_path))

        if model_path.is_file() and model_path.stat().st_size > 0:
            print(f"[OK] Model downloaded: {model_path.stat().st_size} bytes")
            return str(model_path)

    except Exception as e:
        print(f"[ERROR] Model download failed: {e}")

    return None

    return model_path


def initialize_landmarker(model_path: str = "models/face_landmarker.task"):
    """
    Initializes a single MediaPipe FaceLandmarker instance using Tasks Vision API.
    """
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    valid_path = ensure_model_asset(model_path)
    if not valid_path or not os.path.exists(valid_path):
        return None

    base_options = BaseOptions(model_asset_path=valid_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )
    return vision.FaceLandmarker.create_from_options(options)


# =====================================================================
# Geometric Calculation Functions (EAR & MAR)
# =====================================================================

def calculate_ear(eye_points: np.ndarray) -> float:
    """
    Calculates Eye Aspect Ratio (EAR) based on Soukupova & Cech (2016):
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    if len(eye_points) < 6:
        return 0.0

    p1, p2, p3, p4, p5, p6 = eye_points[:6]

    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)

    if horizontal <= 1e-6:
        return 0.0

    return float((v1 + v2) / (2.0 * horizontal))


def calculate_mar(
    corner_left: np.ndarray,
    corner_right: np.ndarray,
    top_center: np.ndarray,
    bot_center: np.ndarray,
    top_left: np.ndarray,
    bot_left: np.ndarray,
    top_right: np.ndarray,
    bot_right: np.ndarray
) -> float:
    """
    Calculates Mouth Aspect Ratio (MAR):
        MAR = (||top_left - bot_left|| + ||top_center - bot_center|| + ||top_right - bot_right||) / (2 * ||corner_left - corner_right||)
    """
    v_center = np.linalg.norm(top_center - bot_center)
    v_left = np.linalg.norm(top_left - bot_left)
    v_right = np.linalg.norm(top_right - bot_right)
    horizontal = np.linalg.norm(corner_left - corner_right)

    if horizontal <= 1e-6:
        return 0.0

    return float((v_left + v_center + v_right) / (2.0 * horizontal))


# =====================================================================
# Core Decision / Evaluation Function
# =====================================================================

def evaluate_driver_state(
    ear_left: float,
    ear_right: float,
    mar: float,
    eye_closed_frames: int,
    mouth_open_frames: int,
    ear_threshold: float = 0.22,
    mar_threshold: float = 0.50,
    eye_consecutive_frames: int = 20,
    mouth_consecutive_frames: int = 25,
    face_detected: bool = True,
    head_pose: dict = None,
    head_direction: str = "FORWARD",
    look_away_frames: int = 0,
    look_away_duration: float = 0.0,
    look_away_threshold_seconds: float = 2.0,
    phone_data: Optional[Dict[str, Any]] = None,
) -> dict:
    """
    Single, documented decision/status function for driver state evaluation.
    This pure-function contract can be consumed directly by a FastAPI backend
    or WebSocket streamer without parsing UI strings.

    Returns:
        dict: Standardized driver state evaluation payload.
    """
    ear_avg = float((ear_left + ear_right) / 2.0) if face_detected else 0.0

    # Extract phone telemetry
    phone_detected = bool(phone_data and phone_data.get("phone_detected", False))
    phone_confidence = float(phone_data.get("phone_confidence", 0.0)) if phone_data else 0.0
    phone_status = phone_data.get("phone_detection_status", "NO_PHONE") if phone_data else "NO_PHONE"
    phone_alert = bool(phone_data and phone_data.get("phone_alert", False))
    phone_boxes = phone_data.get("boxes", []) if phone_data else []
    phone_payload = {
        "enabled": bool(phone_data.get("enabled", True)) if phone_data else True,
        "model_available": bool(phone_data.get("model_available", False)) if phone_data else False,
        "phone_detected": phone_detected,
        "phone_confidence": round(phone_confidence, 3),
        "phone_detection_status": phone_status,
        "phone_alert": phone_alert,
        "phone_alert_event": bool(phone_data.get("phone_alert_event", False)) if phone_data else False,
        "boxes": phone_boxes,
        "proximity_hint": phone_data.get("proximity_hint") if phone_data else None,
        "last_detection_timestamp": phone_data.get("last_detection_timestamp") if phone_data else None,
        "inference_timestamp": phone_data.get("inference_timestamp") if phone_data else None,
        "error": phone_data.get("error") if phone_data else None,
    }

    if not face_detected:
        return {
            "face_detected": False,
            "metrics": {
                "ear_left": 0.0,
                "ear_right": 0.0,
                "ear_avg": 0.0,
                "mar": 0.0,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "phone_confidence": round(phone_confidence, 3),
            },
            "counters": {
                "eye_closed_frames": 0,
                "mouth_open_frames": 0,
                "look_away_frames": 0,
                "look_away_duration": 0.0,
            },
            "states": {
                "eye_state": "NO_FACE",
                "mouth_state": "NO_FACE",
                "primary_status": "No Face Detected",
                "head_direction": "NO_FACE",
                "road_attention": "NO_FACE",
                "phone_detection_status": phone_status,
            },
            "alerts": {
                "drowsiness_warning": False,
                "yawn_alert": False,
                "dual_alert": False,
                "look_away_warning": False,
                "phone_alert": phone_alert,
            },
            "head_pose": {
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "direction": "NO_FACE",
                "available": False,
            },
            "phone": phone_payload,
            # Top-level convenience aliases
            "phone_detected": phone_detected,
            "phone_confidence": round(phone_confidence, 3),
            "phone_detection_status": phone_status,
            "phone_alert": phone_alert,
        }

    # Evaluate eye closure state
    if eye_closed_frames >= eye_consecutive_frames:
        eye_state = "DROWSINESS_WARNING"
        drowsiness_warning = True
    elif eye_closed_frames > 0:
        eye_state = "EYES_CLOSED"
        drowsiness_warning = False
    else:
        eye_state = "EYES_OPEN"
        drowsiness_warning = False

    # Evaluate mouth yawning state
    if mouth_open_frames >= mouth_consecutive_frames:
        mouth_state = "YAWNING_ALERT"
        yawn_alert = True
    elif mouth_open_frames > 0:
        mouth_state = "POSSIBLE_YAWN"
        yawn_alert = False
    else:
        mouth_state = "MOUTH_NORMAL"
        yawn_alert = False

    dual_alert = drowsiness_warning and yawn_alert

    # Evaluate head pose and road attention independently from fatigue
    pose_available = bool(head_pose is not None and isinstance(head_pose, dict) and "yaw" in head_pose)
    yaw_val = round(float(head_pose["yaw"]), 1) if pose_available else 0.0
    pitch_val = round(float(head_pose["pitch"]), 1) if pose_available else 0.0
    roll_val = round(float(head_pose["roll"]), 1) if pose_available else 0.0

    look_away_warning = bool(
        look_away_duration >= look_away_threshold_seconds
        and head_direction not in ("FORWARD", "NO_FACE")
    )

    if head_direction == "FORWARD":
        road_attention = "ATTENTIVE"
    elif look_away_warning:
        road_attention = "DISTRACTED"
    elif head_direction in ("LEFT", "RIGHT", "UP", "DOWN"):
        road_attention = "LOOKING_AWAY"
    else:
        road_attention = "ATTENTIVE"

    # Determine primary readable status without overwriting concurrent alerts
    if dual_alert:
        primary_status = "CRITICAL: DROWSINESS & YAWNING!"
    elif drowsiness_warning:
        primary_status = "DROWSINESS WARNING!"
    elif yawn_alert:
        primary_status = "YAWNING ALERT!"
    elif phone_alert:
        primary_status = "PHONE DETECTED: Check driver context."
    elif look_away_warning:
        primary_status = f"DISTRACTION WARNING: Looking {head_direction}!"
    elif eye_state == "EYES_CLOSED" and mouth_state == "POSSIBLE_YAWN":
        primary_status = f"Closed ({eye_closed_frames}) & Yawn ({mouth_open_frames})"
    elif eye_state == "EYES_CLOSED":
        primary_status = f"Eyes Closed ({eye_closed_frames}/{eye_consecutive_frames})"
    elif mouth_state == "POSSIBLE_YAWN":
        primary_status = f"Possible Yawn ({mouth_open_frames}/{mouth_consecutive_frames})"
    elif road_attention == "LOOKING_AWAY":
        primary_status = f"Looking {head_direction} ({look_away_duration:.1f}s)"
    else:
        primary_status = "NORMAL (Driver Alert)"

    return {
        "face_detected": True,
        "metrics": {
            "ear_left": round(float(ear_left), 3),
            "ear_right": round(float(ear_right), 3),
            "ear_avg": round(float(ear_avg), 3),
            "mar": round(float(mar), 3),
            "yaw": yaw_val,
            "pitch": pitch_val,
            "roll": roll_val,
            "phone_confidence": round(phone_confidence, 3),
        },
        "counters": {
            "eye_closed_frames": eye_closed_frames,
            "mouth_open_frames": mouth_open_frames,
            "look_away_frames": look_away_frames,
            "look_away_duration": round(float(look_away_duration), 2),
        },
        "states": {
            "eye_state": eye_state,
            "mouth_state": mouth_state,
            "primary_status": primary_status,
            "head_direction": head_direction,
            "road_attention": road_attention,
            "phone_detection_status": phone_status,
        },
        "alerts": {
            "drowsiness_warning": drowsiness_warning,
            "yawn_alert": yawn_alert,
            "dual_alert": dual_alert,
            "look_away_warning": look_away_warning,
            "phone_alert": phone_alert,
        },
        "head_pose": {
            "yaw": yaw_val,
            "pitch": pitch_val,
            "roll": roll_val,
            "direction": head_direction,
            "available": pose_available,
        },
        "phone": phone_payload,
        # Top-level convenience aliases
        "phone_detected": phone_detected,
        "phone_confidence": round(phone_confidence, 3),
        "phone_detection_status": phone_status,
        "phone_alert": phone_alert,
    }


# =====================================================================
# Visualization / Drawing Helpers
# =====================================================================

def draw_driver_mesh(frame: np.ndarray, landmarks, w: int, h: int, eye_color: tuple, mouth_color: tuple):
    """
    Renders eye contours and mouth connections in one drawing pass.
    """
    from mediapipe.tasks.python.vision import FaceLandmarksConnections

    def to_px(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h], dtype=np.int32)

    # 1. Draw Eye Contours
    r_pts = np.array([to_px(i) for i in RIGHT_EYE_CONTOUR]).reshape((-1, 1, 2))
    l_pts = np.array([to_px(i) for i in LEFT_EYE_CONTOUR]).reshape((-1, 1, 2))
    cv2.polylines(frame, [r_pts], isClosed=True, color=eye_color, thickness=1, lineType=cv2.LINE_AA)
    cv2.polylines(frame, [l_pts], isClosed=True, color=eye_color, thickness=1, lineType=cv2.LINE_AA)

    # 2. Draw Mouth Connections
    for conn in FaceLandmarksConnections.FACE_LANDMARKS_LIPS:
        pt1 = tuple(to_px(conn.start))
        pt2 = tuple(to_px(conn.end))
        cv2.line(frame, pt1, pt2, mouth_color, 1, cv2.LINE_AA)


# =====================================================================
# Main Engine Video Loop
# =====================================================================

def run_driver_monitor(
    camera_index: int = 0,
    ear_threshold: float = 0.22,
    mar_threshold: float = 0.50,
    eye_consecutive_frames: int = 20,
    mouth_consecutive_frames: int = 25,
    look_away_threshold_seconds: float = 2.0,
    max_frames: int = None,
    headless: bool = False,
    model_path: str = "models/face_landmarker.task",
    phone_model_path: str = "models/yolov8n.pt",
):
    """
    Runs combined webcam ingestion loop, MediaPipe landmark extraction,
    concurrent drowsiness/yawning detection, head pose calibration, road attention tracking,
    and real-time mobile phone presence detection.
    """
    import mediapipe as mp

    print("=" * 72)
    print(" Driver Fatigue & Distraction Safety Monitor - Combined Driver Engine ")
    print("=" * 72)
    print(f"Camera Index:                {camera_index}")
    print(f"EAR Threshold:               {ear_threshold:.2f} (Consecutive Frames: {eye_consecutive_frames})")
    print(f"MAR Threshold:               {mar_threshold:.2f} (Consecutive Frames: {mouth_consecutive_frames})")
    print(f"Look-Away Threshold:         {look_away_threshold_seconds:.1f}s")
    print(f"Model Path:                  {model_path}")
    print(f"Phone Model Path:            {phone_model_path}")
    print("=" * 72)

    # 1. Initialize Landmarker
    landmarker = initialize_landmarker(model_path)
    if landmarker is None:
        print("[ERROR] Failed to initialize MediaPipe FaceLandmarker.")
        return 1

    # 2. Initialize Phone Detector & Calibrator
    phone_detector = PhoneDetector(phone_model_path) if PhoneDetector else None
    calibrator = HeadPoseCalibrator() if HeadPoseCalibrator else None

    # 3. Open Camera
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"\n[ERROR] Failed to open camera at index {camera_index}.")
        print("Please check camera connection and privacy permissions.")
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK] Camera connected ({width}x{height})")
    print("[*] Engine running. Press 'q' in video window to exit.\n")

    frame_count = 0
    eye_closed_frames = 0
    mouth_open_frames = 0
    look_away_frames = 0
    look_away_start_time = None
    look_away_duration = 0.0
    consecutive_face_missing_frames = 0
    window_name = "Driver Safety Monitor - Combined Driver Engine (Prototype 4)"

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARNING] Could not read frame from camera. Exiting.")
                break

            frame_count += 1
            h, w = frame.shape[:2]
            now = time.monotonic()

            # Ingest frame into MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = landmarker.detect(mp_image)

            face_detected = len(detection_result.face_landmarks) > 0
            ear_left = 0.0
            ear_right = 0.0
            mar_val = 0.0
            pose = None
            head_direction = "NO_FACE"
            landmarks = None

            if face_detected:
                consecutive_face_missing_frames = 0
                landmarks = detection_result.face_landmarks[0]

                def to_pixel(idx):
                    lm = landmarks[idx]
                    return np.array([lm.x * w, lm.y * h], dtype=np.float32)

                # Eye landmarks
                r_pts = np.array([to_pixel(i) for i in RIGHT_EYE_INDICES])
                l_pts = np.array([to_pixel(i) for i in LEFT_EYE_INDICES])
                ear_right = calculate_ear(r_pts)
                ear_left = calculate_ear(l_pts)
                ear_avg = (ear_right + ear_left) / 2.0

                # Mouth landmarks
                p_c_left = to_pixel(MOUTH_CORNER_LEFT)
                p_c_right = to_pixel(MOUTH_CORNER_RIGHT)
                p_top_c = to_pixel(UPPER_LIP_CENTER)
                p_bot_c = to_pixel(LOWER_LIP_CENTER)
                p_top_l = to_pixel(UPPER_LIP_LEFT)
                p_bot_l = to_pixel(LOWER_LIP_LEFT)
                p_top_r = to_pixel(UPPER_LIP_RIGHT)
                p_bot_r = to_pixel(LOWER_LIP_RIGHT)
                mar_val = calculate_mar(
                    p_c_left, p_c_right,
                    p_top_c, p_bot_c,
                    p_top_l, p_bot_l,
                    p_top_r, p_bot_r
                )

                # Head Pose Estimation & Neutral Calibration
                if estimate_head_pose is not None:
                    try:
                        pose = estimate_head_pose(landmarks, w, h)
                        if pose is not None:
                            if calibrator and not calibrator.is_calibrated:
                                calibrator.add_sample(pose)
                            neutral = calibrator.get_neutral() if calibrator else None
                            head_direction = classify_head_direction(pose, neutral_pose=neutral)
                        else:
                            head_direction = "NO_FACE"
                    except Exception:
                        pose = None
                        head_direction = "NO_FACE"
                else:
                    head_direction = "FORWARD"

                # Update frame counters for fatigue
                if ear_avg < ear_threshold:
                    eye_closed_frames += 1
                else:
                    eye_closed_frames = max(0, eye_closed_frames - 1)

                if mar_val >= mar_threshold:
                    mouth_open_frames += 1
                else:
                    mouth_open_frames = max(0, mouth_open_frames - 1)

                # Update road attention counters
                if head_direction in ("LEFT", "RIGHT", "UP", "DOWN"):
                    if look_away_start_time is None:
                        look_away_start_time = now
                    look_away_duration = now - look_away_start_time
                    look_away_frames += 1
                elif head_direction == "FORWARD":
                    look_away_start_time = None
                    look_away_duration = 0.0
                    look_away_frames = 0
                else:
                    if look_away_start_time is not None:
                        look_away_duration = now - look_away_start_time
                        look_away_frames += 1

            else:
                consecutive_face_missing_frames += 1
                eye_closed_frames = 0
                mouth_open_frames = 0
                if look_away_start_time is not None and consecutive_face_missing_frames <= 15:
                    look_away_duration = now - look_away_start_time
                    look_away_frames += 1
                    head_direction = "LOOKING_AWAY"
                else:
                    look_away_start_time = None
                    look_away_duration = 0.0
                    look_away_frames = 0
                    head_direction = "NO_FACE"

            # 4. Mobile Phone Detection (Reusing frame & landmarks)
            phone_data = None
            if phone_detector:
                try:
                    phone_data = phone_detector.detect(frame, face_landmarks=landmarks)
                except Exception:
                    phone_data = None

            # 5. Evaluate unified driver state via documented decision function
            state = evaluate_driver_state(
                ear_left=ear_left,
                ear_right=ear_right,
                mar=mar_val,
                eye_closed_frames=eye_closed_frames,
                mouth_open_frames=mouth_open_frames,
                ear_threshold=ear_threshold,
                mar_threshold=mar_threshold,
                eye_consecutive_frames=eye_consecutive_frames,
                mouth_consecutive_frames=mouth_consecutive_frames,
                face_detected=face_detected,
                head_pose=pose,
                head_direction=head_direction,
                look_away_frames=look_away_frames,
                look_away_duration=look_away_duration,
                look_away_threshold_seconds=look_away_threshold_seconds,
                phone_data=phone_data,
            )

            # Determine contour colors based on states
            if state["alerts"]["drowsiness_warning"]:
                eye_color = (0, 0, 255)      # Red
            elif state["states"]["eye_state"] == "EYES_CLOSED":
                eye_color = (0, 165, 255)    # Amber
            else:
                eye_color = (0, 220, 0)      # Green

            if state["alerts"]["yawn_alert"]:
                mouth_color = (0, 0, 255)    # Red
            elif state["states"]["mouth_state"] == "POSSIBLE_YAWN":
                mouth_color = (0, 165, 255)  # Amber
            else:
                mouth_color = (0, 220, 0)    # Green

            # Draw visual landmarks if face present
            if face_detected:
                draw_driver_mesh(frame, landmarks, w, h, eye_color, mouth_color)

            # Draw Head Pose Telemetry
            if draw_head_pose_info is not None:
                neutral = calibrator.get_neutral() if calibrator else None
                draw_head_pose_info(frame, pose, head_direction, neutral_pose=neutral)

            # Draw Phone Detections (boxes & status)
            if draw_phone_detection is not None and phone_data:
                draw_phone_detection(frame, phone_data)

            # If prolonged look-away warning active, draw dedicated banner
            if state["alerts"]["look_away_warning"]:
                cv2.putText(
                    frame,
                    f"DISTRACTION ALERT: Looking {head_direction} ({look_away_duration:.1f}s)",
                    (20, 192),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            # 6. Render Telemetry HUD Card
            cv2.rectangle(frame, (10, 10), (490, 140), (15, 15, 15), -1)
            cv2.rectangle(frame, (10, 10), (490, 140), (55, 55, 55), 1)

            # Primary status line
            overall_color = (0, 220, 0)
            any_critical = (
                state["alerts"]["dual_alert"]
                or state["alerts"]["drowsiness_warning"]
                or state["alerts"]["yawn_alert"]
                or state["alerts"]["look_away_warning"]
            )
            if any_critical:
                overall_color = (0, 0, 255)
            elif (
                state["states"]["eye_state"] == "EYES_CLOSED"
                or state["states"]["mouth_state"] == "POSSIBLE_YAWN"
                or state["states"]["road_attention"] == "LOOKING_AWAY"
                or state["phone_detected"]
            ):
                overall_color = (0, 165, 255)

            cv2.putText(
                frame,
                f"Status: {state['states']['primary_status']}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                overall_color,
                2
            )

            # Line 2: Eye Telemetry
            eye_info = (
                f"Eyes: {state['states']['eye_state']} | "
                f"EAR: {state['metrics']['ear_avg']:.3f} | "
                f"Closed: {state['counters']['eye_closed_frames']}/{eye_consecutive_frames}"
            )
            cv2.putText(frame, eye_info, (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)

            # Line 3: Mouth Telemetry
            mouth_info = (
                f"Mouth: {state['states']['mouth_state']} | "
                f"MAR: {state['metrics']['mar']:.3f} | "
                f"Yawn: {state['counters']['mouth_open_frames']}/{mouth_consecutive_frames}"
            )
            cv2.putText(frame, mouth_info, (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)

            # Line 4: Concurrent Alert Badges
            drowsy_b = "[DROWSY: ON]" if state["alerts"]["drowsiness_warning"] else "[DROWSY: OFF]"
            yawn_b = "[YAWN: ON]" if state["alerts"]["yawn_alert"] else "[YAWN: OFF]"
            distract_b = "[GAZE: ON]" if state["alerts"]["look_away_warning"] else "[GAZE: OFF]"
            phone_b = "[PHONE: ON]" if state["alerts"]["phone_alert"] else "[PHONE: OFF]"
            cv2.putText(
                frame,
                f"{drowsy_b}  {yawn_b}  {distract_b}  {phone_b}",
                (20, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (0, 0, 255) if any_critical else (0, 200, 0),
                1
            )

            # Line 5: Coursework Disclaimer
            cv2.putText(
                frame,
                "Driver Safety Monitor (Coursework Prototype) - Multi-Signal AI",
                (20, 131),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (120, 120, 120),
                1
            )

            # Flashing border warning when any critical alert is active
            if any_critical and (frame_count % 6 < 3):
                border_color = (0, 0, 255)
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), border_color, 6)

            # Footer
            cv2.putText(frame, "Press 'q' to exit", (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # GUI output
            if not headless:
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("[*] User pressed 'q'. Exiting driver monitor.")
                    break

            if max_frames and frame_count >= max_frames:
                print(f"[*] Reached max test frames ({max_frames}). Stopping.")
                break

    except KeyboardInterrupt:
        print("\n[*] Interrupted by user.")
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        print(f"[OK] Camera released and clean shutdown completed. (Processed {frame_count} frames)")

    return 0


# =====================================================================
# Synthetic Tests (EAR, MAR, Decision Engine, Head Pose, Attention & Phone)
# =====================================================================

def run_synthetic_tests() -> bool:
    """
    Executes automated synthetic unit tests verifying EAR math, MAR math,
    head pose geometry, road attention, and mobile phone detection states.
    """
    print("\n" + "=" * 60)
    print(" Running Synthetic Validation Tests for Driver Monitor ")
    print("=" * 60)

    # 1. EAR Test
    open_eye = np.array([
        [10.0, 30.0], [15.0, 24.0], [25.0, 24.0],
        [30.0, 30.0], [25.0, 36.0], [15.0, 36.0]
    ])
    closed_eye = np.array([
        [10.0, 30.0], [15.0, 29.5], [25.0, 29.5],
        [30.0, 30.0], [25.0, 30.5], [15.0, 30.5]
    ])
    ear_open = calculate_ear(open_eye)
    ear_closed = calculate_ear(closed_eye)
    assert ear_open > 0.25, f"Expected open eye EAR > 0.25, got {ear_open}"
    assert ear_closed < 0.10, f"Expected closed eye EAR < 0.10, got {ear_closed}"
    print(f"[PASS] calculate_ear(): open={ear_open:.3f}, closed={ear_closed:.3f}")

    # 2. MAR Test
    corner_l = np.array([20.0, 50.0])
    corner_r = np.array([80.0, 50.0])
    top_c_norm, bot_c_norm = np.array([50.0, 48.5]), np.array([50.0, 51.5])
    top_l_norm, bot_l_norm = np.array([35.0, 49.0]), np.array([35.0, 51.0])
    top_r_norm, bot_r_norm = np.array([65.0, 49.0]), np.array([65.0, 51.0])
    mar_normal = calculate_mar(corner_l, corner_r, top_c_norm, bot_c_norm, top_l_norm, bot_l_norm, top_r_norm, bot_r_norm)

    top_c_yawn, bot_c_yawn = np.array([50.0, 25.0]), np.array([50.0, 75.0])
    top_l_yawn, bot_l_yawn = np.array([35.0, 30.0]), np.array([35.0, 70.0])
    top_r_yawn, bot_r_yawn = np.array([65.0, 30.0]), np.array([65.0, 70.0])
    mar_yawn = calculate_mar(corner_l, corner_r, top_c_yawn, bot_c_yawn, top_l_yawn, bot_l_yawn, top_r_yawn, bot_r_yawn)

    assert mar_normal < 0.20, f"Expected normal MAR < 0.20, got {mar_normal}"
    assert mar_yawn > 0.60, f"Expected yawn MAR > 0.60, got {mar_yawn}"
    print(f"[PASS] calculate_mar(): normal={mar_normal:.3f}, yawning={mar_yawn:.3f}")

    # 3. Decision Engine: Normal State
    s_norm = evaluate_driver_state(0.30, 0.30, 0.08, 0, 0, 0.22, 0.50, 20, 25)
    assert s_norm["states"]["eye_state"] == "EYES_OPEN"
    assert s_norm["states"]["mouth_state"] == "MOUTH_NORMAL"
    assert s_norm["alerts"]["drowsiness_warning"] is False
    assert s_norm["alerts"]["yawn_alert"] is False
    assert s_norm["alerts"]["look_away_warning"] is False
    assert s_norm["alerts"]["phone_alert"] is False
    assert s_norm["states"]["road_attention"] == "ATTENTIVE"
    print("[PASS] evaluate_driver_state(): Normal State Verified")

    # 4. Decision Engine: Drowsiness Warning Only
    s_drowsy = evaluate_driver_state(0.15, 0.14, 0.08, 20, 0, 0.22, 0.50, 20, 25)
    assert s_drowsy["states"]["eye_state"] == "DROWSINESS_WARNING"
    assert s_drowsy["alerts"]["drowsiness_warning"] is True
    assert s_drowsy["alerts"]["yawn_alert"] is False
    assert "DROWSINESS WARNING" in s_drowsy["states"]["primary_status"]
    print("[PASS] evaluate_driver_state(): Drowsiness Warning Verified")

    # 5. Decision Engine: Yawn Alert Only
    s_yawn = evaluate_driver_state(0.30, 0.31, 0.65, 0, 25, 0.22, 0.50, 20, 25)
    assert s_yawn["states"]["mouth_state"] == "YAWNING_ALERT"
    assert s_yawn["alerts"]["yawn_alert"] is True
    assert s_yawn["alerts"]["drowsiness_warning"] is False
    assert "YAWNING ALERT" in s_yawn["states"]["primary_status"]
    print("[PASS] evaluate_driver_state(): Yawning Alert Verified")

    # 6. Decision Engine: Dual Concurrent Alert
    s_dual = evaluate_driver_state(0.15, 0.14, 0.65, 20, 25, 0.22, 0.50, 20, 25)
    assert s_dual["alerts"]["dual_alert"] is True
    assert s_dual["alerts"]["drowsiness_warning"] is True
    assert s_dual["alerts"]["yawn_alert"] is True
    assert "CRITICAL" in s_dual["states"]["primary_status"]
    print("[PASS] evaluate_driver_state(): Dual Concurrent Alert Verified")

    # 7. Road Attention: Brief Look Away (< threshold -> No Warning, Separate from Fatigue)
    pose_left = {"yaw": -24.5, "pitch": 2.1, "roll": -1.0}
    s_glance = evaluate_driver_state(
        0.30, 0.30, 0.08, 0, 0,
        head_pose=pose_left,
        head_direction="LEFT",
        look_away_frames=10,
        look_away_duration=0.5,
        look_away_threshold_seconds=2.0
    )
    assert s_glance["states"]["road_attention"] == "LOOKING_AWAY"
    assert s_glance["alerts"]["look_away_warning"] is False
    assert s_glance["alerts"]["drowsiness_warning"] is False
    assert s_glance["metrics"]["yaw"] == -24.5
    print("[PASS] evaluate_driver_state(): Brief Glance Away Verified (No Warning)")

    # 8. Road Attention: Sustained Look Away (>= threshold -> Look-Away Warning, Separate from Fatigue)
    s_distracted = evaluate_driver_state(
        0.30, 0.30, 0.08, 0, 0,
        head_pose=pose_left,
        head_direction="LEFT",
        look_away_frames=60,
        look_away_duration=2.5,
        look_away_threshold_seconds=2.0
    )
    assert s_distracted["states"]["road_attention"] == "DISTRACTED"
    assert s_distracted["alerts"]["look_away_warning"] is True
    assert s_distracted["alerts"]["drowsiness_warning"] is False
    assert s_distracted["alerts"]["yawn_alert"] is False
    assert "DISTRACTION WARNING" in s_distracted["states"]["primary_status"]
    print("[PASS] evaluate_driver_state(): Sustained Look Away Verified (Distraction Warning Active)")

    # 9. Road Attention: Reset on Return to FORWARD
    pose_forward = {"yaw": 1.2, "pitch": -0.8, "roll": 0.5}
    s_reset = evaluate_driver_state(
        0.30, 0.30, 0.08, 0, 0,
        head_pose=pose_forward,
        head_direction="FORWARD",
        look_away_frames=0,
        look_away_duration=0.0,
        look_away_threshold_seconds=2.0
    )
    assert s_reset["states"]["road_attention"] == "ATTENTIVE"
    assert s_reset["alerts"]["look_away_warning"] is False
    print("[PASS] evaluate_driver_state(): Return to FORWARD Resets Attention Timer")

    # 10. No Face State Handling
    s_noface = evaluate_driver_state(0.0, 0.0, 0.0, 0, 0, face_detected=False)
    assert s_noface["face_detected"] is False
    assert s_noface["states"]["head_direction"] == "NO_FACE"
    assert s_noface["states"]["road_attention"] == "NO_FACE"
    assert s_noface["alerts"]["look_away_warning"] is False
    assert s_noface["alerts"]["phone_alert"] is False
    print("[PASS] evaluate_driver_state(): No Face State Verified")

    # 11. Phone object detection is reported without assuming driver use.
    phone_vis = {
        "phone_detected": True,
        "phone_confidence": 0.85,
        "phone_detection_status": "PHONE_DETECTED",
        "phone_alert": True,
        "boxes": [{"x1": 500, "y1": 400, "x2": 580, "y2": 460, "confidence": 0.85, "status": "VISIBLE"}],
    }
    s_phone_vis = evaluate_driver_state(
        0.30, 0.30, 0.08, 0, 0,
        head_pose=pose_forward,
        head_direction="FORWARD",
        phone_data=phone_vis
    )
    assert s_phone_vis["states"]["phone_detection_status"] == "PHONE_DETECTED"
    assert s_phone_vis["alerts"]["phone_alert"] is True
    assert s_phone_vis["alerts"]["drowsiness_warning"] is False
    assert s_phone_vis["alerts"]["look_away_warning"] is False
    print("[PASS] evaluate_driver_state(): Phone Detected (Use Not Inferred)")

    # 12. Near-face proximity remains a separate hint, not a use claim.
    phone_use = {
        "phone_detected": True,
        "phone_confidence": 0.92,
        "phone_detection_status": "PHONE_DETECTED",
        "phone_alert": True,
        "proximity_hint": "NEAR_FACE",
        "boxes": [{"x1": 200, "y1": 180, "x2": 260, "y2": 260, "confidence": 0.92, "status": "NEAR_FACE"}],
    }
    s_phone_use = evaluate_driver_state(
        0.30, 0.30, 0.08, 0, 0,
        head_pose=pose_forward,
        head_direction="FORWARD",
        phone_data=phone_use
    )
    assert s_phone_use["states"]["phone_detection_status"] == "PHONE_DETECTED"
    assert s_phone_use["alerts"]["phone_alert"] is True
    assert s_phone_use["alerts"]["drowsiness_warning"] is False
    assert s_phone_use["alerts"]["look_away_warning"] is False
    assert "PHONE DETECTED" in s_phone_use["states"]["primary_status"]
    print("[PASS] evaluate_driver_state(): Phone Detection Alert")

    print("=" * 60)
    print(" All Synthetic Unit Tests PASSED Successfully! ")
    print("=" * 60 + "\n")
    return True


# =====================================================================
# Main CLI Entry Point
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Driver Fatigue & Distraction Safety Monitor - Combined Driver Engine")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--ear-thresh", type=float, default=0.22, help="EAR threshold for eye closure (default: 0.22)")
    parser.add_argument("--mar-thresh", type=float, default=0.50, help="MAR threshold for yawning (default: 0.50)")
    parser.add_argument("--eye-frames", type=int, default=20, help="Consecutive closed-eye frames before warning (default: 20)")
    parser.add_argument("--yawn-frames", type=int, default=25, help="Consecutive open-mouth frames before alert (default: 25)")
    parser.add_argument("--look-away-thresh", type=float, default=2.0, help="Consecutive look-away duration before warning (default: 2.0s)")
    parser.add_argument("--frames", type=int, default=None, help="Exit after N frames (for automated verification)")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI display window")
    parser.add_argument("--model-path", type=str, default="models/face_landmarker.task", help="Path to MediaPipe model asset")
    parser.add_argument("--phone-model-path", type=str, default="models/yolov8n.pt", help="Path to YOLOv8 phone model weights")
    parser.add_argument("--run-tests", action="store_true", help="Run automated synthetic validation tests and exit")
    args = parser.parse_args()

    if args.run_tests:
        success = run_synthetic_tests()
        sys.exit(0 if success else 1)

    exit_code = run_driver_monitor(
        camera_index=args.camera,
        ear_threshold=args.ear_thresh,
        mar_threshold=args.mar_thresh,
        eye_consecutive_frames=args.eye_frames,
        mouth_consecutive_frames=args.yawn_frames,
        look_away_threshold_seconds=args.look_away_thresh,
        max_frames=args.frames,
        headless=args.headless,
        model_path=args.model_path,
        phone_model_path=args.phone_model_path,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
