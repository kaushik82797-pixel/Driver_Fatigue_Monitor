"""
Mobile Phone Detection Module
Driver Fatigue & Distraction Safety Monitor

Detects mobile phone presence in real-time using a lightweight
YOLOv8 object detection model (YOLOv8n).

Reports phone object presence separately from any driver-use classification.
Face proximity is exposed only as a geometric hint and is not proof of use.

License & Model Information:
- Model Architecture: YOLOv8n (Nano) by Ultralytics
- Pretrained weights trained on the COCO dataset (Class 67: 'cell phone')
- License: AGPL-3.0 (Ultralytics Open Source License)
- Reference: https://github.com/ultralytics/ultralytics

Performance Optimization:
- Frame cadence / skipping (runs inference every N frames, e.g., 3 frames)
  to preserve ~30 FPS webcam processing on CPU.
- Rising-edge alert events avoid repeated notifications for sustained detections.
"""

import os
import math
import copy
import queue
import threading
import time
from typing import Optional, List, Dict, Any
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
    Real-time YOLOv8 phone presence detector. Spatial proximity may be returned
    as a geometric hint; this class does not classify driver phone use.
    """

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence_threshold: float = 0.40,
        usage_proximity_threshold: float = 1.3,  # Retained for constructor compatibility.
        cadence_frames: int = 3,
        consecutive_alert_frames: int = 2,
        cadence: Optional[int] = None,
        device: str = "cpu",
        autoload: bool = True,
        enabled: bool = True,
    ):
        self.model_path = os.path.abspath(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.usage_proximity_threshold = usage_proximity_threshold
        effective_cadence = cadence if cadence is not None else cadence_frames
        self.cadence_frames = max(1, effective_cadence)
        self.consecutive_alert_frames = max(1, consecutive_alert_frames)
        self.device = str(device)
        self.enabled = bool(enabled)

        self.model = None
        self.is_available = False
        self.error_message = None
        self._load_lock = threading.Lock()
        self._result_lock = threading.Lock()
        self._inference_queue: queue.Queue = queue.Queue(maxsize=1)
        self._inference_stop = threading.Event()
        self._inference_thread: Optional[threading.Thread] = None

        self._frame_counter = 0  # Synchronous detect cadence (legacy API).
        self._submitted_frame_counter = 0
        self._event_active = False
        self._miss_streak = 0
        self._last_detection_timestamp = None
        self._last_result: Dict[str, Any] = self._empty_result(
            "DISABLED" if not self.enabled else "MODEL_LOADING",
            enabled=self.enabled,
        )

        if autoload and self.enabled:
            self._initialize_model()

    @staticmethod
    def _empty_result(status: str, enabled: bool = True, error: Optional[str] = None) -> Dict[str, Any]:
        return {
            "enabled": enabled,
            "model_available": False,
            "phone_detected": False,
            "phone_confidence": 0.0,
            "phone_detection_status": status,
            "phone_alert": False,
            "phone_alert_event": False,
            "boxes": [],
            "last_detection_timestamp": None,
            "inference_timestamp": None,
            "error": error,
        }

    def _initialize_model(self):
        """Load weights once; failures remain visible and do not stop monitoring."""
        with self._load_lock:
            if self.is_available:
                return True
            if not self.enabled:
                self.error_message = None
                self._store_result(self._empty_result("DISABLED", enabled=False))
                return False
            if not os.path.isfile(self.model_path):
                self.is_available = False
                self.error_message = f"YOLO model file not found at: {self.model_path}"
                self._store_result(self._empty_result("MODEL_UNAVAILABLE", error=self.error_message))
                return False

            try:
                from ultralytics import YOLO
                self.model = YOLO(self.model_path)
                self.is_available = True
                self.error_message = None
                self._store_result(self._empty_result("NO_PHONE"))
                return True
            except Exception as exc:
                self.is_available = False
                self.error_message = f"Failed to load YOLO model: {exc}"
                self.model = None
                self._store_result(self._empty_result("MODEL_UNAVAILABLE", error=self.error_message))
                return False

    def start_background(self) -> None:
        """Start one bounded inference thread; model loading happens off the camera loop."""
        if not self.enabled:
            self._store_result(self._empty_result("DISABLED", enabled=False))
            return
        if self._inference_thread and self._inference_thread.is_alive():
            return
        # Retry model initialization when a new monitoring session starts.
        self.error_message = None
        while True:
            try:
                self._inference_queue.get_nowait()
            except queue.Empty:
                break
        self._inference_stop.clear()
        self._inference_thread = threading.Thread(
            target=self._inference_loop, name="PhoneDetectionWorker", daemon=True
        )
        self._inference_thread.start()

    def _inference_loop(self) -> None:
        if not self._initialize_model():
            return
        while not self._inference_stop.is_set():
            try:
                item = self._inference_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            frame, landmarks = item
            try:
                result = self.detect(frame, face_landmarks=landmarks, force_inference=True)
            except Exception as exc:
                self.error_message = f"YOLO inference failed: {exc}"
                result = self._empty_result("ERROR", error=self.error_message)
                result["model_available"] = self.is_available
                result["inference_timestamp"] = time.time()
                result["last_detection_timestamp"] = self._last_detection_timestamp
            self._store_result(result)
        # The inference thread owns the loaded network. Drop it after shutdown so
        # an optional CUDA session does not pin resources between monitor runs.
        self.model = None
        self.is_available = False
        try:
            import gc
            gc.collect()
            if self.device != "cpu":
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception:
            pass

    def submit_frame(self, frame: np.ndarray, face_landmarks: Optional[Any] = None) -> Dict[str, Any]:
        """Queue at most the newest frame; never waits for YOLO inference."""
        if not self.enabled:
            return self._empty_result("DISABLED", enabled=False)
        self._submitted_frame_counter += 1
        if (self._submitted_frame_counter - 1) % self.cadence_frames == 0:
            if ((self._inference_thread is None or not self._inference_thread.is_alive())
                    and self.error_message is None):
                self.start_background()
            if self._inference_thread and self._inference_thread.is_alive():
                item = (frame.copy(), face_landmarks)
                try:
                    self._inference_queue.put_nowait(item)
                except queue.Full:
                    try:
                        self._inference_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._inference_queue.put_nowait(item)
                    except queue.Full:
                        pass
        return self.get_latest_result()

    def _store_result(self, result: Dict[str, Any]) -> None:
        with self._result_lock:
            self._last_result = copy.deepcopy(result)

    def get_latest_result(self) -> Dict[str, Any]:
        with self._result_lock:
            result = copy.deepcopy(self._last_result)
        result["model_available"] = self.is_available or self.model is not None
        result["enabled"] = self.enabled
        return result

    def get_model_status(self) -> Dict[str, Any]:
        if not self.enabled:
            status = "DISABLED"
        elif self.error_message:
            status = "MODEL_UNAVAILABLE" if "not found" in self.error_message.lower() else "ERROR"
        elif self.is_available:
            status = "READY"
        elif self._inference_thread and self._inference_thread.is_alive():
            status = "LOADING"
        else:
            status = "NOT_LOADED"
        return {
            "enabled": self.enabled,
            "available": self.is_available,
            "status": status,
            "model_path": self.model_path,
            "confidence_threshold": self.confidence_threshold,
            "inference_interval_frames": self.cadence_frames,
            "device": self.device,
            "error": self.error_message,
        }

    def stop_background(self) -> None:
        self._inference_stop.set()
        try:
            self._inference_queue.put_nowait(None)
        except queue.Full:
            try:
                self._inference_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._inference_queue.put_nowait(None)
            except queue.Full:
                pass
        if self._inference_thread and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=2.0)
        if not self._inference_thread or not self._inference_thread.is_alive():
            self._inference_thread = None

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
                phone_detection_status (str: NO_PHONE, PHONE_DETECTED, MODEL_UNAVAILABLE, ERROR)
                phone_alert (bool)
                boxes (list of dicts with x1, y1, x2, y2, conf, status)
        """
        if not self.enabled:
            return self._empty_result("DISABLED", enabled=False)
        if self.model is None and not self._initialize_model():
            return self._empty_result("MODEL_UNAVAILABLE", error=self.error_message)

        should_run = force_inference or (self._frame_counter % self.cadence_frames == 0)
        self._frame_counter += 1

        if not should_run:
            return self.get_latest_result()

        h, w = frame.shape[:2]

        try:
            # Run YOLO inference specifically filtering for cell phone class (67)
            results = self.model(
                frame,
                classes=[CELL_PHONE_CLASS_ID],
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            self.error_message = f"YOLO inference failed: {exc}"
            result = self._empty_result("ERROR", error=self.error_message)
            result.update({"model_available": self.is_available,
                           "inference_timestamp": time.time(),
                           "last_detection_timestamp": self._last_detection_timestamp})
            self._store_result(result)
            return result

        detected_boxes: List[Dict[str, Any]] = []
        highest_conf = 0.0
        phone_near_face = False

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

                near_face = False
                if face_center_x is not None and face_diag is not None:
                    # Check distance from ear points to phone box perimeter
                    dist_left_ear = _point_to_box_dist(ear_left_xy[0], ear_left_xy[1], x1, y1, x2, y2) if ear_left_xy else 9999.0
                    dist_right_ear = _point_to_box_dist(ear_right_xy[0], ear_right_xy[1], x1, y1, x2, y2) if ear_right_xy else 9999.0
                    min_ear_dist = min(dist_left_ear, dist_right_ear)

                    # Check distance from face center to phone box perimeter
                    dist_face = _point_to_box_dist(face_center_x, face_center_y, x1, y1, x2, y2)

                    # Proximity criteria:
                    # Geometric hint only: near ear or in front of face.
                    if min_ear_dist < (0.35 * face_diag):
                        near_face = True
                    elif dist_face < (0.20 * face_diag):
                        near_face = True

                box_status = "NEAR_FACE" if near_face else "VISIBLE"
                if near_face:
                    phone_near_face = True

                detected_boxes.append({
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(conf, 3),
                    "status": box_status,
                })

        has_phone = len(detected_boxes) > 0
        now = time.time()
        prior_event_active = self._event_active
        if has_phone:
            self._miss_streak = 0
            self._event_active = True
            self._last_detection_timestamp = now
        else:
            self._miss_streak += 1
            if self._miss_streak >= self.consecutive_alert_frames:
                self._event_active = False

        # Proximity is only a geometric hint. It does not establish that the
        # driver is using the phone; the explicit status always reports detection.
        proximity_hint = "NEAR_FACE" if phone_near_face else ("VISIBLE" if has_phone else None)
        result = {
            "enabled": self.enabled,
            "model_available": self.is_available,
            "phone_detected": has_phone,
            "phone_confidence": round(highest_conf, 3),
            "phone_detection_status": "PHONE_DETECTED" if has_phone else "NO_PHONE",
            "phone_alert": has_phone,
            "phone_alert_event": has_phone and not prior_event_active,
            "boxes": detected_boxes,
            "proximity_hint": proximity_hint,
            # Retained as an always-empty legacy key; no use classifier is made.
            "usage_reason": None,
            "last_detection_timestamp": self._last_detection_timestamp,
            "inference_timestamp": now,
            "error": None,
        }
        self.error_message = None
        self._store_result(result)
        return result


def draw_phone_detection(
    frame: np.ndarray,
    phone_data: Dict[str, Any],
) -> np.ndarray:
    """
    Renders phone bounding boxes and a neutral detection label.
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

        color = (0, 165, 255)  # Amber: object detected, use is not established.
        label = f"PHONE DETECTED ({conf:.2f})"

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
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    # Persistent, single banner while a detection is active (not repeated events).
    if alert:
        cv2.putText(
            frame,
            "PHONE DETECTED",
            (20, 222),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )

    return frame
