"""
Automated unit tests for Road Attention Monitoring & Fatigue Separation.
Verifies:
- Looking away direction detection (LEFT, RIGHT, UP, DOWN)
- Look-away continuous duration tracking
- Look-away threshold warnings
- Timer reset upon return to FORWARD
- Fatigue independence (looking away does NOT trigger drowsiness or yawn warnings)
- Missing face handling
"""

import pytest
from vision.driver_monitor import evaluate_driver_state
from vision.head_pose import classify_head_direction


def test_road_attention_attentive_when_forward():
    """Verify driver is classified as ATTENTIVE when looking forward."""
    pose = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    direction = classify_head_direction(pose)
    assert direction == "FORWARD"

    state = evaluate_driver_state(
        ear_left=0.30, ear_right=0.30, mar=0.10,
        eye_closed_frames=0, mouth_open_frames=0,
        head_pose=pose, head_direction=direction,
        look_away_frames=0, look_away_duration=0.0,
        look_away_threshold_seconds=2.0
    )
    assert state["states"]["road_attention"] == "ATTENTIVE"
    assert state["alerts"]["look_away_warning"] is False
    assert state["alerts"]["drowsiness_warning"] is False
    assert state["alerts"]["yawn_alert"] is False
    assert "NORMAL" in state["states"]["primary_status"]


def test_brief_look_away_does_not_trigger_warning():
    """Verify glancing away for less than the duration threshold does NOT trigger a warning."""
    pose_left = {"yaw": -22.0, "pitch": 0.0, "roll": 0.0}
    direction = classify_head_direction(pose_left)
    assert direction == "LEFT"

    # Glance of 0.8s with threshold of 2.0s
    state = evaluate_driver_state(
        ear_left=0.30, ear_right=0.30, mar=0.10,
        eye_closed_frames=0, mouth_open_frames=0,
        head_pose=pose_left, head_direction=direction,
        look_away_frames=20, look_away_duration=0.8,
        look_away_threshold_seconds=2.0
    )
    assert state["states"]["road_attention"] == "LOOKING_AWAY"
    assert state["alerts"]["look_away_warning"] is False
    assert state["alerts"]["drowsiness_warning"] is False
    assert state["alerts"]["yawn_alert"] is False
    assert "Looking LEFT" in state["states"]["primary_status"]


def test_prolonged_look_away_triggers_warning():
    """Verify looking away for >= threshold triggers look_away_warning."""
    for test_dir, yaw, pitch in [
        ("LEFT", -25.0, 0.0),
        ("RIGHT", 25.0, 0.0),
        ("UP", 0.0, -25.0),
        ("DOWN", 0.0, 25.0),
    ]:
        pose = {"yaw": yaw, "pitch": pitch, "roll": 0.0}
        direction = classify_head_direction(pose)
        assert direction == test_dir

        state = evaluate_driver_state(
            ear_left=0.30, ear_right=0.30, mar=0.10,
            eye_closed_frames=0, mouth_open_frames=0,
            head_pose=pose, head_direction=direction,
            look_away_frames=70, look_away_duration=2.4,
            look_away_threshold_seconds=2.0
        )
        assert state["states"]["road_attention"] == "DISTRACTED"
        assert state["alerts"]["look_away_warning"] is True
        assert state["alerts"]["drowsiness_warning"] is False
        assert state["alerts"]["yawn_alert"] is False
        assert "DISTRACTION WARNING" in state["states"]["primary_status"]


def test_road_attention_timer_reset():
    """Verify timer reset when returning to FORWARD immediately clears warning."""
    # After prolonged distraction, driver looks forward again
    pose_forward = {"yaw": 0.5, "pitch": -0.5, "roll": 0.0}
    direction = classify_head_direction(pose_forward)
    assert direction == "FORWARD"

    state = evaluate_driver_state(
        ear_left=0.30, ear_right=0.30, mar=0.10,
        eye_closed_frames=0, mouth_open_frames=0,
        head_pose=pose_forward, head_direction=direction,
        look_away_frames=0, look_away_duration=0.0,
        look_away_threshold_seconds=2.0
    )
    assert state["states"]["road_attention"] == "ATTENTIVE"
    assert state["alerts"]["look_away_warning"] is False
    assert state["counters"]["look_away_duration"] == 0.0
    assert state["counters"]["look_away_frames"] == 0


def test_fatigue_and_attention_independence():
    """Verify looking away does not cause drowsiness or yawn alert, and vice-versa."""
    # 1. Looking away while eyes open and mouth normal -> ONLY distraction alert, no fatigue
    pose_right = {"yaw": 28.0, "pitch": 0.0, "roll": 0.0}
    s1 = evaluate_driver_state(
        ear_left=0.30, ear_right=0.30, mar=0.10,
        eye_closed_frames=0, mouth_open_frames=0,
        head_pose=pose_right, head_direction="RIGHT",
        look_away_frames=80, look_away_duration=2.7,
        look_away_threshold_seconds=2.0
    )
    assert s1["alerts"]["look_away_warning"] is True
    assert s1["alerts"]["drowsiness_warning"] is False
    assert s1["alerts"]["yawn_alert"] is False

    # 2. Looking forward while drowsy -> ONLY drowsiness alert, no distraction
    pose_fwd = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    s2 = evaluate_driver_state(
        ear_left=0.12, ear_right=0.13, mar=0.10,
        eye_closed_frames=25, mouth_open_frames=0,
        head_pose=pose_fwd, head_direction="FORWARD",
        look_away_frames=0, look_away_duration=0.0,
        look_away_threshold_seconds=2.0
    )
    assert s2["alerts"]["drowsiness_warning"] is True
    assert s2["alerts"]["look_away_warning"] is False
    assert s2["alerts"]["yawn_alert"] is False

    # 3. Looking forward while yawning -> ONLY yawn alert, no distraction
    s3 = evaluate_driver_state(
        ear_left=0.30, ear_right=0.30, mar=0.65,
        eye_closed_frames=0, mouth_open_frames=30,
        head_pose=pose_fwd, head_direction="FORWARD",
        look_away_frames=0, look_away_duration=0.0,
        look_away_threshold_seconds=2.0
    )
    assert s3["alerts"]["yawn_alert"] is True
    assert s3["alerts"]["look_away_warning"] is False
    assert s3["alerts"]["drowsiness_warning"] is False


def test_no_face_handling():
    """Verify NO_FACE does not trigger false distraction alerts."""
    state = evaluate_driver_state(
        ear_left=0.0, ear_right=0.0, mar=0.0,
        eye_closed_frames=0, mouth_open_frames=0,
        face_detected=False
    )
    assert state["face_detected"] is False
    assert state["states"]["head_direction"] == "NO_FACE"
    assert state["states"]["road_attention"] == "NO_FACE"
    assert state["alerts"]["look_away_warning"] is False
    assert state["alerts"]["drowsiness_warning"] is False
    assert state["alerts"]["yawn_alert"] is False
    assert state["counters"]["look_away_duration"] == 0.0
