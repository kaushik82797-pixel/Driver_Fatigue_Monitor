"""
Head Pose Estimation & Neutral Calibration Module
Driver Fatigue & Distraction Safety Monitor

Estimates 3D head orientation (Yaw, Pitch, Roll) using MediaPipe FaceLandmarker points
and OpenCV solvePnP with camera-aligned canonical 3D coordinates.

Features:
- Fixed 3D facial coordinate geometry preventing ~180° pitch flipping bugs.
- Angle normalization handling +/-180° wrapping.
- Neutral head-pose calibrator across stable frames.
- Relative angle classification for FORWARD, LEFT, RIGHT, UP, DOWN, NO_FACE.

Angles:
    yaw   - horizontal rotation (negative: left, positive: right)
    pitch - vertical rotation (negative: up, positive: down)
    roll  - lateral tilt (negative: counter-clockwise, positive: clockwise)
"""

from typing import Optional, Dict, Any, List, Tuple
import cv2
import numpy as np


# MediaPipe FaceLandmarker landmark indices
# Image-left/right naming is used to avoid ambiguity.
FACE_LANDMARK_IDS = [
    1,    # Nose tip
    152,  # Chin
    33,   # Eye outer corner - image left
    263,  # Eye outer corner - image right
    61,   # Mouth corner - image left
    291,  # Mouth corner - image right
]


# Canonical 3D face reference model in OpenCV camera coordinate convention:
# X-axis points to image right (+X)
# Y-axis points downwards (+Y)
# Z-axis points into the scene / away from the camera (+Z)
FACE_3D_MODEL = np.array([
    (0.0, 0.0, 0.0),          # 1: Nose tip (origin anchor)
    (0.0, 330.0, 65.0),       # 152: Chin (downwards +Y, behind nose +Z)
    (-225.0, -170.0, 135.0),  # 33: Eye outer corner - image left (left -X, upwards -Y, behind nose +Z)
    (225.0, -170.0, 135.0),   # 263: Eye outer corner - image right (right +X, upwards -Y, behind nose +Z)
    (-150.0, 150.0, 125.0),   # 61: Mouth corner - image left (left -X, downwards +Y, behind nose +Z)
    (150.0, 150.0, 125.0),    # 291: Mouth corner - image right (right +X, downwards +Y, behind nose +Z)
], dtype=np.float64)


def normalize_angle(angle: float) -> float:
    """Normalize angle to the range [-180.0, 180.0) degrees."""
    return ((float(angle) + 180.0) % 360.0) - 180.0


def angle_difference(angle: float, neutral: float) -> float:
    """Compute shortest signed angular difference (angle - neutral) in [-180.0, 180.0)."""
    return normalize_angle(float(angle) - float(neutral))


class HeadPoseCalibrator:
    """
    Calibrates neutral driver head pose over multiple stable frames while looking straight.
    Computes robust median neutral angles and tracks calibration status.
    """

    def __init__(self, target_samples: int = 15, max_deviation: float = 15.0):
        self.target_samples = max(1, target_samples)
        self.max_deviation = max_deviation
        self.samples: List[Tuple[float, float, float]] = []
        self.is_calibrated = False
        self.neutral_angles: Dict[str, float] = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    def reset(self):
        """Clears accumulated samples and resets neutral angles to zero."""
        self.samples.clear()
        self.is_calibrated = False
        self.neutral_angles = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

    def add_sample(self, pose: Optional[Dict[str, Any]]) -> bool:
        """
        Adds a sample during the calibration phase if stable.
        Returns True once calibration has completed.
        """
        if pose is None:
            return self.is_calibrated

        yaw = normalize_angle(pose.get("yaw", 0.0))
        pitch = normalize_angle(pose.get("pitch", 0.0))
        roll = normalize_angle(pose.get("roll", 0.0))

        # Discard extreme outliers during neutral setup
        if abs(yaw) > self.max_deviation * 2 or abs(pitch) > self.max_deviation * 2:
            return self.is_calibrated

        self.samples.append((yaw, pitch, roll))

        if len(self.samples) >= self.target_samples:
            arr = np.array(self.samples, dtype=np.float64)
            self.neutral_angles = {
                "yaw": float(np.median(arr[:, 0])),
                "pitch": float(np.median(arr[:, 1])),
                "roll": float(np.median(arr[:, 2])),
            }
            self.is_calibrated = True

        return self.is_calibrated

    def set_neutral(self, yaw: float, pitch: float, roll: float):
        """Manually sets the neutral baseline angles."""
        self.neutral_angles = {
            "yaw": normalize_angle(yaw),
            "pitch": normalize_angle(pitch),
            "roll": normalize_angle(roll),
        }
        self.is_calibrated = True

    def get_neutral(self) -> Dict[str, float]:
        """Returns the current neutral baseline angles."""
        return dict(self.neutral_angles)

    def status(self) -> Dict[str, Any]:
        """Returns the calibration status and neutral angles."""
        return {
            "is_calibrated": self.is_calibrated,
            "samples_collected": len(self.samples),
            "target_samples": self.target_samples,
            "neutral_angles": dict(self.neutral_angles),
        }


def _get_image_points(landmarks, frame_width: int, frame_height: int) -> np.ndarray:
    """Convert selected normalized MediaPipe landmarks to pixel coordinates."""
    if landmarks is None or len(landmarks) <= max(FACE_LANDMARK_IDS):
        raise ValueError("Insufficient face landmarks")

    points = []
    for index in FACE_LANDMARK_IDS:
        landmark = landmarks[index]
        x = float(landmark.x) * frame_width
        y = float(landmark.y) * frame_height
        points.append((x, y))

    return np.asarray(points, dtype=np.float64)


def estimate_head_pose(
    landmarks,
    frame_width: int,
    frame_height: int,
    camera_matrix=None,
    distortion_coefficients=None,
) -> Optional[Dict[str, Any]]:
    """
    Estimate head orientation from MediaPipe face landmarks.

    Returns:
        Dictionary containing yaw, pitch, roll, and pose vectors.
        Returns None when pose estimation fails or landmarks are missing.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive")

    if landmarks is None or len(landmarks) <= max(FACE_LANDMARK_IDS):
        return None

    try:
        image_points = _get_image_points(landmarks, frame_width, frame_height)
    except (ValueError, IndexError, TypeError, AttributeError):
        return None

    if camera_matrix is None:
        focal_length = float(frame_width)
        camera_matrix = np.array([
            [focal_length, 0, frame_width / 2.0],
            [0, focal_length, frame_height / 2.0],
            [0, 0, 1.0],
        ], dtype=np.float64)

    if distortion_coefficients is None:
        distortion_coefficients = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            FACE_3D_MODEL,
            image_points,
            camera_matrix,
            distortion_coefficients,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        pitch = normalize_angle(angles[0])
        yaw = normalize_angle(angles[1])
        roll = normalize_angle(angles[2])

        return {
            "yaw": pitch if False else yaw,  # standard ordering
            "pitch": pitch,
            "roll": roll,
            "rotation_vector": rotation_vector.flatten().tolist(),
            "translation_vector": translation_vector.flatten().tolist(),
        }

    except (cv2.error, Exception):
        return None


def classify_head_direction(
    pose: Optional[Dict[str, Any]],
    yaw_threshold: float = 15.0,
    pitch_threshold: float = 15.0,
    neutral_pose: Optional[Dict[str, float]] = None,
) -> str:
    """
    Classify head direction relative to calibrated neutral angles.

    Direction labels:
        FORWARD - looking at road within threshold window
        LEFT    - turned left
        RIGHT   - turned right
        UP      - looking up
        DOWN    - looking down
        NO_FACE - no face detected or pose estimation unavailable
    """
    if pose is None:
        return "NO_FACE"

    yaw = pose.get("yaw", 0.0)
    pitch = pose.get("pitch", 0.0)

    neutral_yaw = 0.0
    neutral_pitch = 0.0

    if neutral_pose is not None:
        neutral_yaw = neutral_pose.get("yaw", 0.0)
        neutral_pitch = neutral_pose.get("pitch", 0.0)
    elif "delta_yaw" in pose and "delta_pitch" in pose:
        delta_yaw = pose["delta_yaw"]
        delta_pitch = pose["delta_pitch"]
        return _classify_from_deltas(delta_yaw, delta_pitch, yaw_threshold, pitch_threshold)

    delta_yaw = angle_difference(yaw, neutral_yaw)
    delta_pitch = angle_difference(pitch, neutral_pitch)

    return _classify_from_deltas(delta_yaw, delta_pitch, yaw_threshold, pitch_threshold)


def _classify_from_deltas(
    delta_yaw: float,
    delta_pitch: float,
    yaw_thresh: float,
    pitch_thresh: float,
) -> str:
    if delta_yaw <= -yaw_thresh:
        return "LEFT"
    if delta_yaw >= yaw_thresh:
        return "RIGHT"
    if delta_pitch <= -pitch_thresh:
        return "UP"
    if delta_pitch >= pitch_thresh:
        return "DOWN"
    return "FORWARD"


def draw_head_pose_info(
    frame: np.ndarray,
    pose: Optional[Dict[str, Any]],
    direction: str,
    neutral_pose: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Draw head pose angles and direction on the webcam frame."""
    if pose is None:
        cv2.putText(
            frame,
            "Head Pose: Not Available",
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
        return frame

    yaw = pose.get("yaw", 0.0)
    pitch = pose.get("pitch", 0.0)
    roll = pose.get("roll", 0.0)

    if neutral_pose is not None:
        d_yaw = angle_difference(yaw, neutral_pose.get("yaw", 0.0))
        d_pitch = angle_difference(pitch, neutral_pose.get("pitch", 0.0))
        text = (
            f"Head: {direction} | "
            f"Yaw: {d_yaw:+.1f} deg | "
            f"Pitch: {d_pitch:+.1f} deg"
        )
    else:
        text = (
            f"Head: {direction} | "
            f"Yaw: {yaw:+.1f} deg | "
            f"Pitch: {pitch:+.1f} deg | "
            f"Roll: {roll:+.1f} deg"
        )

    cv2.putText(
        frame,
        text,
        (20, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    return frame
