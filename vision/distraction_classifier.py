"""Lazy-loaded State Farm classifier for full camera frames."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "driver_distraction_mobilenetv2.keras"
SMOKE_MARKER = PROJECT_ROOT / "models" / ".training_smoke_only"
try:
    from config import CLASS_NAMES, IMG_SIZE
except ImportError:
    CLASS_NAMES = ["Safe driving", "Texting right", "Talking on phone right", "Texting left",
                   "Talking on phone left", "Operating radio", "Drinking", "Reaching behind",
                   "Hair and makeup", "Talking to passenger"]
    IMG_SIZE = (224, 224)


class DistractionClassifier:
    """Predict State Farm behavior from a full driver/cabin image, at a bounded cadence."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, cadence: int = 5,
                 confidence_threshold: float = 0.55):
        self.model_path = Path(model_path)
        self.cadence = max(1, int(cadence))
        self.confidence_threshold = float(confidence_threshold)
        self.model = None
        self.available = False
        self.error: str | None = None
        self._load_attempted = False
        self._frame_index = 0
        self._last_prediction: dict[str, Any] = self._unavailable("Model not loaded")
        self._lock = threading.Lock()

    @staticmethod
    def _unavailable(reason: str) -> dict[str, Any]:
        return {"available": False, "predicted_class": None, "class_id": None,
                "confidence": 0.0, "status": "MODEL_UNAVAILABLE", "error": reason}

    def reset(self) -> None:
        """Reset frame index and cached prediction on session start/stop to prevent stale detections."""
        with self._lock:
            self._frame_index = 0
            if self.available:
                self._last_prediction = {
                    "available": True,
                    "predicted_class": None,
                    "class_id": None,
                    "confidence": 0.0,
                    "confidence_percent": 0.0,
                    "status": "READY",
                    "error": None,
                }
            else:
                self._last_prediction = self._unavailable(self.error or "Model not loaded")

    def load(self) -> bool:
        """Load once, preserving a useful error when weights or TensorFlow are unavailable."""
        with self._lock:
            if self._load_attempted:
                return self.available
            self._load_attempted = True
            if not self.model_path.is_file():
                self.error = f"Model file not found: {self.model_path}"
                self._last_prediction = self._unavailable(self.error)
                return False
            try:
                import tensorflow as tf
                self.model = tf.keras.models.load_model(self.model_path)
                if int(self.model.output_shape[-1]) != len(CLASS_NAMES):
                    raise ValueError(f"Expected {len(CLASS_NAMES)} outputs, found {self.model.output_shape[-1]}")
                if SMOKE_MARKER.exists():
                    raise ValueError("This is a reduced-data smoke model. Run full training before deployment.")
                self.available = True
                self.error = None
                self._last_prediction = {
                    "available": True, "predicted_class": None, "class_id": None,
                    "confidence": 0.0, "confidence_percent": 0.0,
                    "status": "READY", "error": None,
                }
                return True
            except Exception as exc:
                self.model = None
                self.available = False
                self.error = f"Could not load distraction model: {exc}"
                self._last_prediction = self._unavailable(self.error)
                return False

    @staticmethod
    def preprocess(frame: np.ndarray) -> np.ndarray:
        """Resize full BGR frame, convert to RGB and MobileNetV2 [-1,1] input."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty image array")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_AREA)
        batch = resized.astype(np.float32)[None, ...]
        return batch / 127.5 - 1.0

    def predict(self, frame: np.ndarray, force: bool = False) -> dict[str, Any]:
        """Return cached prediction between cadence frames to limit CPU work."""
        self._frame_index += 1
        if not force and self._frame_index % self.cadence != 1:
            return dict(self._last_prediction)
        if not self.load():
            return dict(self._last_prediction)
        try:
            probabilities = np.asarray(self.model.predict(self.preprocess(frame), verbose=0))[0]
            if probabilities.shape != (len(CLASS_NAMES),):
                raise ValueError(f"Expected {len(CLASS_NAMES)} class probabilities, got {probabilities.shape}")
            class_index = int(np.argmax(probabilities))
            confidence = float(probabilities[class_index])
            self._last_prediction = {
                "available": True,
                "predicted_class": CLASS_NAMES[class_index],
                "class_id": f"c{class_index}",
                "confidence": round(confidence, 4),
                "confidence_percent": round(confidence * 100.0, 1),
                "status": "DISTRACTION_DETECTED" if class_index != 0 and confidence >= self.confidence_threshold
                         else "SAFE_DRIVING" if class_index == 0 and confidence >= self.confidence_threshold
                         else "LOW_CONFIDENCE",
                "error": None,
                "updated_at": time.time(),
            }
        except Exception as exc:
            self.error = f"Prediction failed: {exc}"
            self._last_prediction = self._unavailable(self.error)
        return dict(self._last_prediction)
