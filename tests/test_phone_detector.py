"""
Unit tests for Mobile Phone Detection module (vision/phone_detector.py).
Tests phone detection, proximity classification (PHONE_VISIBLE vs PHONE_USAGE),
cadence frame skipping, temporal debounce, overlay drawing, and graceful error handling.
"""

import sys
import pathlib
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

# Ensure project root is in sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.phone_detector import PhoneDetector, draw_phone_detection, CELL_PHONE_CLASS_ID


class DummyLandmark:
    """Mock MediaPipe NormalizedLandmark."""
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


def _create_mock_face_landmarks():
    """Generates 478 mock face landmarks with known ear and center positions."""
    landmarks = [DummyLandmark(0.5, 0.5) for _ in range(478)]
    # Left ear / jaw (MediaPipe 454) at normalized (0.68, 0.48)
    landmarks[454] = DummyLandmark(0.68, 0.48)
    # Right ear / jaw (MediaPipe 234) at normalized (0.32, 0.48)
    landmarks[234] = DummyLandmark(0.32, 0.48)
    # Nose tip (1) at normalized (0.50, 0.50)
    landmarks[1] = DummyLandmark(0.50, 0.50)
    # Chin (152) at normalized (0.50, 0.70)
    landmarks[152] = DummyLandmark(0.50, 0.70)
    # Forehead (10) at normalized (0.50, 0.30)
    landmarks[10] = DummyLandmark(0.50, 0.30)
    return landmarks


def _create_mock_yolo_result(boxes_data):
    """
    Creates a mock Ultralytics Results object.
    boxes_data: list of tuples (x1, y1, x2, y2, confidence, class_id)
    """
    mock_res = Mock()
    if not boxes_data:
        mock_boxes = Mock()
        mock_boxes.data = []
        mock_boxes.__len__ = Mock(return_value=0)
        mock_boxes.__iter__ = Mock(return_value=iter([]))
        mock_res.boxes = mock_boxes
        return [mock_res]

    class MockBox:
        def __init__(self, x1, y1, x2, y2, conf, cls_id):
            self.xyxy = [np.array([x1, y1, x2, y2], dtype=np.float32)]
            self.conf = [conf]
            self.cls = [cls_id]

    mock_box_objs = [MockBox(*b) for b in boxes_data]
    mock_boxes = Mock()
    mock_boxes.__len__ = Mock(return_value=len(mock_box_objs))
    mock_boxes.__iter__ = Mock(side_effect=lambda: iter(mock_box_objs))
    mock_res.boxes = mock_boxes
    return [mock_res]


def test_missing_model_file_handled_gracefully(tmp_path):
    """PhoneDetector should not crash when model file does not exist."""
    fake_path = str(tmp_path / "nonexistent_model.pt")
    detector = PhoneDetector(model_path=fake_path)
    assert detector.model is None

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(frame)
    assert res["phone_detected"] is False
    assert res["phone_detection_status"] == "MODEL_UNAVAILABLE"
    assert res["phone_alert"] is False


def test_no_phone_detected():
    """Verify clean response when no phone is present in frame."""
    detector = PhoneDetector(cadence=1)
    mock_model = Mock()
    mock_model.return_value = _create_mock_yolo_result([])
    detector.model = mock_model

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(frame)

    assert res["phone_detected"] is False
    assert res["phone_detection_status"] == "NO_PHONE"
    assert res["phone_alert"] is False
    assert res["phone_confidence"] == 0.0
    assert len(res["boxes"]) == 0


def test_other_classes_ignored():
    """Verify detections of other COCO classes (e.g. person=0, cup=41) are ignored."""
    detector = PhoneDetector(cadence=1)
    mock_model = Mock()
    # Class 0 (person) and class 41 (cup)
    mock_model.return_value = _create_mock_yolo_result([
        (100, 100, 300, 400, 0.90, 0),
        (50, 50, 80, 80, 0.75, 41),
    ])
    detector.model = mock_model

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(frame)

    assert res["phone_detected"] is False
    assert res["phone_detection_status"] == "NO_PHONE"


def test_phone_visible_away_from_head():
    """
    Verify phone detected away from the driver's head (e.g. dashboard mount at bottom left)
    is classified as PHONE_VISIBLE and does NOT trigger PHONE_USAGE alert.
    """
    detector = PhoneDetector(cadence=1, consecutive_alert_frames=2)
    mock_model = Mock()
    # Phone bounding box in bottom left corner: [20, 350, 100, 450]
    # Class 67 (cell phone) with 0.88 confidence
    mock_model.return_value = _create_mock_yolo_result([
        (20, 350, 100, 450, 0.88, CELL_PHONE_CLASS_ID),
    ])
    detector.model = mock_model

    lm = _create_mock_face_landmarks()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 1
    res1 = detector.detect(frame, face_landmarks=lm)
    assert res1["phone_detected"] is True
    assert res1["phone_detection_status"] == "PHONE_VISIBLE"
    assert res1["phone_alert"] is False

    # Frame 2
    res2 = detector.detect(frame, face_landmarks=lm)
    assert res2["phone_detected"] is True
    assert res2["phone_detection_status"] == "PHONE_VISIBLE"
    assert res2["phone_alert"] is False  # Must stay False because phone is not held to ear/face


def test_phone_usage_near_ear_triggers_alert_after_debounce():
    """
    Verify phone detected adjacent to the driver's ear (talking on phone)
    is classified as PHONE_USAGE and triggers phone_alert after debounce frames.
    """
    detector = PhoneDetector(cadence=1, consecutive_alert_frames=2)
    mock_model = Mock()
    # Driver's left ear is at (0.68 * 640, 0.48 * 480) = (435, 230)
    # Phone held right over left ear: [400, 190, 470, 270]
    mock_model.return_value = _create_mock_yolo_result([
        (400, 190, 470, 270, 0.92, CELL_PHONE_CLASS_ID),
    ])
    detector.model = mock_model

    lm = _create_mock_face_landmarks()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 1: Usage detected, but debounce requires 2 consecutive frames
    res1 = detector.detect(frame, face_landmarks=lm)
    assert res1["phone_detected"] is True
    assert res1["phone_detection_status"] == "PHONE_USAGE"
    assert res1["phone_alert"] is False

    # Frame 2: Confirmed debounce -> phone_alert becomes True
    res2 = detector.detect(frame, face_landmarks=lm)
    assert res2["phone_detected"] is True
    assert res2["phone_detection_status"] == "PHONE_USAGE"
    assert res2["phone_alert"] is True
    assert res2["usage_reason"] == "HELD_TO_EAR"


def test_cadence_skipping():
    """Verify that PhoneDetector skips running YOLO every frame when cadence > 1."""
    detector = PhoneDetector(cadence=3)
    mock_model = Mock()
    mock_model.return_value = _create_mock_yolo_result([])
    detector.model = mock_model

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Call 1: Frame 0 (processes)
    detector.detect(frame)
    assert mock_model.call_count == 1

    # Call 2: Frame 1 (skipped)
    detector.detect(frame)
    assert mock_model.call_count == 1

    # Call 3: Frame 2 (skipped)
    detector.detect(frame)
    assert mock_model.call_count == 1

    # Call 4: Frame 3 (processes)
    detector.detect(frame)
    assert mock_model.call_count == 2


def test_draw_phone_detection_overlay():
    """Verify drawing function executes cleanly without throwing exceptions."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. No phone
    phone_data_empty = {
        "phone_detected": False,
        "phone_confidence": 0.0,
        "phone_detection_status": "NO_PHONE",
        "phone_alert": False,
        "boxes": [],
    }
    out1 = draw_phone_detection(frame, phone_data_empty)
    assert out1 is not None

    # 2. Phone visible
    phone_data_visible = {
        "phone_detected": True,
        "phone_confidence": 0.85,
        "phone_detection_status": "PHONE_VISIBLE",
        "phone_alert": False,
        "boxes": [{"bbox": [50, 50, 150, 150], "confidence": 0.85, "status": "PHONE_VISIBLE"}],
    }
    out2 = draw_phone_detection(frame, phone_data_visible)
    assert out2 is not None

    # 3. Phone usage alert
    phone_data_usage = {
        "phone_detected": True,
        "phone_confidence": 0.95,
        "phone_detection_status": "PHONE_USAGE",
        "phone_alert": True,
        "boxes": [{"bbox": [400, 200, 480, 300], "confidence": 0.95, "status": "PHONE_USAGE"}],
    }
    out3 = draw_phone_detection(frame, phone_data_usage)
    assert out3 is not None
