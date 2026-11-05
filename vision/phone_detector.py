"""
Mobile Phone Detection Module
Driver Fatigue & Distraction Safety Monitor

Detects mobile phone presence and usage in real-time using a lightweight
YOLOv8 object detection model (YOLOv8n).

Distinguishes between:
- PHONE_VISIBLE: Phone detected in frame (e.g. mounted on dashboard), not actively in use near face.
- PHONE_USAGE: Phone held near driver's ear/face indicating talking, calling or direct distraction.
- NO_PHONE: No mobile phone detected in frame.
- MODEL_UNAVAILABLE: Model weights missing or initialization failed.

License & Model Information:
- Model Architecture: YOLOv8n (Nano) by Ultralytics
- Pretrained weights trained on the COCO dataset (Class 67: 'cell phone')
- License: AGPL-3.0 (Ultralytics Open Source License)
- Reference: https://github.com/ultralytics/ultralytics

Performance Optimization:
- Frame cadence / skipping (runs inference every N frames, e.g., 3 frames)
  to preserve ~30 FPS webcam processing on CPU.
- Smoothed temporal debounce to prevent single-frame flickering alerts.
"""

import os
import math
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import cv2

CELL_PHONE_CLASS_ID = 67


def _point_to_box_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Computes Euclidean distance from a 2D point to the perimeter of a 2D bounding box."""
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


class PhoneDetector:
    """
    Real-time mobile phone detector leveraging YOLOv8 object detection.
    Analyzes spatial proximity to driver face to distinguish between
    benign phone visibility and dangerous phone usage.
    """

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence_threshold: float = 0.40,
        usage_proximity_threshold: float = 1.3,
        cadence_frames: int = 3,
        consecutive_alert_frames: int = 2,
        cadence: Optional[int] = None,
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.usage_proximity_threshold = usage_proximity_threshold
        effective_cadence = cadence if cadence is not None else cadence_frames
        self.cadence_frames = max(1, effective_cadence)
        self.consecutive_alert_frames = max(1, consecutive_alert_frames)

        self.model = None
        self.is_available = False
        self.error_message = None

        self._frame_counter = 0
        self._usage_streak = 0
        self._last_result: Dict[str, Any] = {
            "phone_detected": False,
            "phone_confidence": 0.0,
            "phone_detection_status": "NO_PHONE",
            "phone_alert": False,
            "boxes": [],
        }

        self._initialize_model()

    def _initialize_model(self):
        """Attempts to load the YOLO model gracefully without crashing."""
        if not os.path.exists(self.model_path):
            self.is_available = False
            self.error_message = f"YOLO model file not found at: {self.model_path}"
            return

        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            self.is_available = True
            self.error_message = None
        except Exception as exc:
            self.is_available = False
            self.error_message = f"Failed to load YOLO model: {exc}"
            self.model = None

    def detect(
        self,
        frame: np.ndarray,
        face_landmarks: Optional[Any] = None,
        force_inference: bool = False,
    ) -> Dict[str, Any]:
        """
        Processes a video frame and returns telephone telemetry.

        Args:
            frame: BGR numpy image frame.
            face_landmarks: Optional list of MediaPipe NormalizedLandmark objects.
            force_inference: If True, bypasses frame cadence skipping.

        Returns:
            Dictionary containing:
                phone_detected (bool)
                phone_confidence (float)
                phone_detection_status (str: NO_PHONE, PHONE_VISIBLE, PHONE_USAGE, MODEL_UNAVAILABLE)
                phone_alert (bool)
                boxes (list of dicts with x1, y1, x2, y2, conf, status)
        """
        if self.model is None:
            return {
                "phone_detected": False,
                "phone_confidence": 0.0,
                "phone_detection_status": "MODEL_UNAVAILABLE",
                "phone_alert": False,
                "boxes": [],
            }

        should_run = force_inference or (self._frame_counter % self.cadence_frames == 0)
        self._frame_counter += 1

        if not should_run and self._last_result["phone_detection_status"] != "MODEL_UNAVAILABLE":
            return dict(self._last_result)

        h, w = frame.shape[:2]

        try:
            # Run YOLO inference specifically filtering for cell phone class (67)
            results = self.model(
                frame,
                classes=[CELL_PHONE_CLASS_ID],
                conf=self.confidence_threshold,
                verbose=False,
            )
        except Exception as exc:
            return {
                "phone_detected": False,
                "phone_confidence": 0.0,
                "phone_detection_status": "NO_PHONE",
                "phone_alert": False,
                "boxes": [],
            }

        detected_boxes: List[Dict[str, Any]] = []
        highest_conf = 0.0
        phone_usage_found = False
        usage_reason = None

        # Compute face center and reference scale if landmarks exist
        face_center_x, face_center_y, face_diag = None, None, None
        ear_left_xy, ear_right_xy = None, None

        if face_landmarks and len(face_landmarks) > 454:
            try:
                xs = [lm.x * w for lm in face_landmarks]
                ys = [lm.y * h for lm in face_landmarks]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                face_center_x = (min_x + max_x) / 2.0
                face_center_y = (min_y + max_y) / 2.0
                face_diag = math.hypot(max_x - min_x, max_y - min_y)

                # MediaPipe landmark indices for left and right outer ears/temples
                ear_left_xy = (face_landmarks[454].x * w, face_landmarks[454].y * h)
                ear_right_xy = (face_landmarks[234].x * w, face_landmarks[234].y * h)
            except Exception:
                face_center_x = None

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                if cls_id != CELL_PHONE_CLASS_ID:
                    continue

                if conf > highest_conf:
                    highest_conf = conf

                x1, y1, x2, y2 = xyxy
                phone_center_x = (x1 + x2) / 2.0
                phone_center_y = (y1 + y2) / 2.0

                is_usage = False
                if face_center_x is not None and face_diag is not None:
                    # Check distance from ear points to phone box perimeter
                    dist_left_ear = _point_to_box_dist(ear_left_xy[0], ear_left_xy[1], x1, y1, x2, y2) if ear_left_xy else 9999.0
                    dist_right_ear = _point_to_box_dist(ear_right_xy[0], ear_right_xy[1], x1, y1, x2, y2) if ear_right_xy else 9999.0
                    min_ear_dist = min(dist_left_ear, dist_right_ear)

                    # Check distance from face center to phone box perimeter
                    dist_face = _point_to_box_dist(face_center_x, face_center_y, x1, y1, x2, y2)

                    # Proximity criteria:
                    # Phone held near ear (ear inside or within 0.35 * face_diag) OR right in front of face (< 0.20 * face_diag)
                    if min_ear_dist < (0.35 * face_diag):
                        is_usage = True
                        usage_reason = "HELD_TO_EAR"
                    elif dist_face < (0.20 * face_diag):
                        is_usage = True
                        usage_reason = "IN_FRONT_OF_FACE"

                box_status = "PHONE_USAGE" if is_usage else "PHONE_VISIBLE"
                if is_usage:
                    phone_usage_found = True

                detected_boxes.append({
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "confidence": round(conf, 3),
                    "status": box_status,
                })

        has_phone = len(detected_boxes) > 0
        if not has_phone:
            detection_status = "NO_PHONE"
            self._usage_streak = 0
            alert_active = False
            usage_reason = None
        else:
            if phone_usage_found:
                detection_status = "PHONE_USAGE"
                self._usage_streak += 1
            else:
                detection_status = "PHONE_VISIBLE"
                self._usage_streak = 0
                usage_reason = None

            # Alert activates only after stable usage frames (debounce against false single-frame flickers)
            alert_active = self._usage_streak >= self.consecutive_alert_frames

        self._last_result = {
            "phone_detected": has_phone,
            "phone_confidence": round(highest_conf, 3),
            "phone_detection_status": detection_status,
            "phone_alert": alert_active,
            "boxes": detected_boxes,
            "usage_reason": usage_reason,
        }

        return dict(self._last_result)


def draw_phone_detection(
    frame: np.ndarray,
    phone_data: Dict[str, Any],
) -> np.ndarray:
    """
    Renders phone bounding boxes and status labels onto the frame.
    Red for confirmed phone usage, amber for visible phone.
    """
    if not phone_data.get("phone_detected", False):
        return frame

    boxes = phone_data.get("boxes", [])
    alert = phone_data.get("phone_alert", False)

    for box in boxes:
        if "bbox" in box:
            x1, y1, x2, y2 = [int(v) for v in box["bbox"]]
        else:
            x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
        conf = box.get("confidence", 0.0)
        status = box.get("status", "PHONE_VISIBLE")

        if status == "PHONE_USAGE":
            color = (0, 0, 255)  # Red
            label = f"PHONE USAGE ({conf:.2f})"
        else:
            color = (0, 165, 255)  # Amber
            label = f"PHONE VISIBLE ({conf:.2f})"

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background pill
        (txt_w, txt_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        pill_y1 = max(0, y1 - txt_h - 6)
        cv2.rectangle(frame, (x1, pill_y1), (x1 + txt_w + 8, y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0) if status == "PHONE_VISIBLE" else (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top-screen banner if confirmed phone usage alert is active
    if alert:
        h, w = frame.shape[:2]
        cv2.putText(
            frame,
            "WARNING: MOBILE PHONE USAGE DETECTED!",
            (20, 222),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return frame
