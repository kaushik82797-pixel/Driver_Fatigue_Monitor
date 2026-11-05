import pytest
import numpy as np
import cv2

from vision.head_pose import (
    classify_head_direction,
    estimate_head_pose,
    draw_head_pose_info,
    normalize_angle,
    angle_difference,
    HeadPoseCalibrator,
    FACE_3D_MODEL,
    FACE_LANDMARK_IDS,
)


def test_no_face():
    assert classify_head_direction(None) == "NO_FACE"


def test_forward_direction():
    pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    assert classify_head_direction(pose) == "FORWARD"


def test_left_direction():
    pose = {"yaw": -25.0, "pitch": 0.0, "roll": 0.0}
    assert classify_head_direction(pose) == "LEFT"


def test_right_direction():
    pose = {"yaw": 25.0, "pitch": 0.0, "roll": 0.0}
    assert classify_head_direction(pose) == "RIGHT"


def test_up_direction():
    pose = {"yaw": 0.0, "pitch": -25.0, "roll": 0.0}
    assert classify_head_direction(pose) == "UP"


def test_down_direction():
    pose = {"yaw": 0.0, "pitch": 25.0, "roll": 0.0}
    assert classify_head_direction(pose) == "DOWN"


def test_custom_threshold():
    pose = {"yaw": 12.0, "pitch": 0.0, "roll": 0.0}
    assert classify_head_direction(
        pose, yaw_threshold=10.0
    ) == "RIGHT"


def test_estimate_head_pose_missing_landmarks():
    assert estimate_head_pose(None, 640, 480) is None


def test_estimate_head_pose_insufficient_landmarks():
    class DummyLandmark:
        x = 0.5
        y = 0.5
    # Less landmarks than max(FACE_LANDMARK_IDS) = 291
    assert estimate_head_pose([DummyLandmark()] * 50, 640, 480) is None


def test_estimate_head_pose_invalid_dimensions():
    with pytest.raises(ValueError):
        estimate_head_pose(None, 0, 480)
    with pytest.raises(ValueError):
        estimate_head_pose(None, 640, -10)


def test_estimate_head_pose_with_valid_landmarks():
    class DummyLandmark:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    # Create dummy landmarks for 478 points
    landmarks = [DummyLandmark(0.5, 0.5) for _ in range(478)]
    # Put realistic normalized face points
    landmarks[1] = DummyLandmark(0.5, 0.5)      # Nose tip
    landmarks[152] = DummyLandmark(0.5, 0.75)   # Chin
    landmarks[33] = DummyLandmark(0.4, 0.4)     # Left eye
    landmarks[263] = DummyLandmark(0.6, 0.4)    # Right eye
    landmarks[61] = DummyLandmark(0.44, 0.65)   # Left mouth
    landmarks[291] = DummyLandmark(0.56, 0.65)  # Right mouth

    pose = estimate_head_pose(landmarks, 640, 480)
    assert pose is not None
    assert "yaw" in pose
    assert "pitch" in pose
    assert "roll" in pose
    assert isinstance(pose["yaw"], float)
    assert isinstance(pose["pitch"], float)
    assert isinstance(pose["roll"], float)


def test_draw_head_pose_info():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # With None pose
    out = draw_head_pose_info(frame, None, "NO_FACE")
    assert out is not None

    # With valid pose
    pose = {"yaw": 5.0, "pitch": -2.0, "roll": 0.5}
    out = draw_head_pose_info(frame, pose, "FORWARD")
    assert out is not None


# =====================================================================
# Additional Tests: Angle Wrapping, Geometry, and Calibration
# =====================================================================

def test_angle_normalization_and_wrapping():
    """Verify that normalize_angle properly folds angles into [-180, 180)."""
    assert normalize_angle(0.0) == 0.0
    assert normalize_angle(90.0) == 90.0
    assert normalize_angle(-90.0) == -90.0
    assert normalize_angle(180.0) == -180.0
    assert normalize_angle(190.0) == -170.0
    assert normalize_angle(-190.0) == 170.0
    assert normalize_angle(360.0) == 0.0
    assert normalize_angle(720.0) == 0.0


def test_angle_difference_near_boundary():
    """Verify angle_difference handles boundary wrapping near +-180 smoothly."""
    # From 179 to -179 should be a difference of +2.0 degrees
    diff = angle_difference(179.0, -179.0)
    assert pytest.approx(diff, abs=1e-3) == -2.0

    diff_reverse = angle_difference(-179.0, 179.0)
    assert pytest.approx(diff_reverse, abs=1e-3) == 2.0


def _build_projected_face_landmarks(yaw_deg: float, pitch_deg: float, roll_deg: float, w=640, h=480):
    """Helper to generate exact synthetic 2D landmarks by projecting 3D model with known Euler rotations."""
    # Build Euler rotation angles in radians
    rx = np.radians(pitch_deg)
    ry = np.radians(yaw_deg)
    rz = np.radians(roll_deg)

    # Standard Tait-Bryan rotation matrix R = Rz * Ry * Rx
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)],
    ])
    Ry = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1],
    ])
    R = Rz @ Ry @ Rx
    rvec, _ = cv2.Rodrigues(R)
    tvec = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)

    focal_length = float(w)
    K = np.array([
        [focal_length, 0, w / 2.0],
        [0, focal_length, h / 2.0],
        [0, 0, 1.0],
    ], dtype=np.float64)

    projected_2d, _ = cv2.projectPoints(FACE_3D_MODEL, rvec, tvec, K, np.zeros((4, 1), dtype=np.float64))
    projected_2d = projected_2d.reshape(-1, 2)

    class DummyLandmark:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    landmarks = [DummyLandmark(0.5, 0.5) for _ in range(478)]
    for idx, (px, py) in zip(FACE_LANDMARK_IDS, projected_2d):
        landmarks[idx] = DummyLandmark(px / w, py / h)

    return landmarks


def test_synthetic_forward_head_pose_projection():
    """Verify mathematically that a face facing directly forward yields ~0 degrees yaw, pitch, roll."""
    lm = _build_projected_face_landmarks(0.0, 0.0, 0.0)
    pose = estimate_head_pose(lm, 640, 480)
    assert pose is not None
    assert pytest.approx(pose["yaw"], abs=1.5) == 0.0
    assert pytest.approx(pose["pitch"], abs=1.5) == 0.0
    assert pytest.approx(pose["roll"], abs=1.5) == 0.0
    assert classify_head_direction(pose) == "FORWARD"


def test_synthetic_pitch_up_and_down_projection():
    """Verify pitch up (negative pitch) and pitch down (positive pitch)."""
    # Pitch UP: -20 degrees
    lm_up = _build_projected_face_landmarks(0.0, -20.0, 0.0)
    pose_up = estimate_head_pose(lm_up, 640, 480)
    assert pose_up is not None
    assert pytest.approx(pose_up["pitch"], abs=2.5) == -20.0
    assert classify_head_direction(pose_up) == "UP"

    # Pitch DOWN: +20 degrees
    lm_down = _build_projected_face_landmarks(0.0, 20.0, 0.0)
    pose_down = estimate_head_pose(lm_down, 640, 480)
    assert pose_down is not None
    assert pytest.approx(pose_down["pitch"], abs=2.5) == 20.0
    assert classify_head_direction(pose_down) == "DOWN"


def test_synthetic_yaw_left_and_right_projection():
    """Verify yaw left (negative yaw) and yaw right (positive yaw)."""
    # Yaw LEFT: -25 degrees
    lm_left = _build_projected_face_landmarks(-25.0, 0.0, 0.0)
    pose_left = estimate_head_pose(lm_left, 640, 480)
    assert pose_left is not None
    assert pytest.approx(pose_left["yaw"], abs=2.5) == -25.0
    assert classify_head_direction(pose_left) == "LEFT"

    # Yaw RIGHT: +25 degrees
    lm_right = _build_projected_face_landmarks(25.0, 0.0, 0.0)
    pose_right = estimate_head_pose(lm_right, 640, 480)
    assert pose_right is not None
    assert pytest.approx(pose_right["yaw"], abs=2.5) == 25.0
    assert classify_head_direction(pose_right) == "RIGHT"


def test_head_pose_calibrator_workflow():
    """Verify neutral calibration accumulator, median computation, and direction classification relative to neutral."""
    calibrator = HeadPoseCalibrator(target_samples=5)
    assert calibrator.is_calibrated is False
    assert calibrator.status()["is_calibrated"] is False

    # Feed 5 samples representing a driver slightly tilted (yaw=4.0, pitch=3.0, roll=-1.0)
    for _ in range(5):
        calibrator.add_sample({"yaw": 4.0, "pitch": 3.0, "roll": -1.0})

    assert calibrator.is_calibrated is True
    neutral = calibrator.get_neutral()
    assert pytest.approx(neutral["yaw"], abs=0.1) == 4.0
    assert pytest.approx(neutral["pitch"], abs=0.1) == 3.0
    assert pytest.approx(neutral["roll"], abs=0.1) == -1.0

    # With this neutral baseline, a pose of (4.0, 3.0, -1.0) should be FORWARD
    current_pose = {"yaw": 4.0, "pitch": 3.0, "roll": -1.0}
    assert classify_head_direction(current_pose, neutral_pose=neutral) == "FORWARD"

    # A pose of (25.0, 3.0, -1.0) is a delta of +21.0 -> RIGHT
    turned_pose = {"yaw": 25.0, "pitch": 3.0, "roll": -1.0}
    assert classify_head_direction(turned_pose, neutral_pose=neutral) == "RIGHT"

    # Test reset
    calibrator.reset()
    assert calibrator.is_calibrated is False
    assert calibrator.status()["samples_collected"] == 0
