"""
Live Webcam Pipeline Test Script
Driver Fatigue & Distraction Safety Monitor

Tests real webcam capture, MediaPipe FaceLandmarker, HeadPose, MobileNetV2,
and YOLOv8 phone detection on actual live camera frames.
"""

import sys
import time
import os
import pathlib
import cv2
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.driver_monitor import (
    initialize_landmarker,
    calculate_ear,
    calculate_mar,
    evaluate_driver_state,
    RIGHT_EYE_INDICES,
    LEFT_EYE_INDICES,
    UPPER_LIP_CENTER,
    LOWER_LIP_CENTER,
    MOUTH_CORNER_LEFT,
    MOUTH_CORNER_RIGHT,
    UPPER_LIP_LEFT,
    LOWER_LIP_LEFT,
    UPPER_LIP_RIGHT,
    LOWER_LIP_RIGHT,
)
from vision.head_pose import estimate_head_pose, classify_head_direction
from vision.distraction_classifier import DistractionClassifier
from vision.phone_detector import PhoneDetector
import mediapipe as mp


def run_live_test(num_frames: int = 25, camera_index: int = 0):
    print("=" * 65)
    print("STARTING LIVE REAL-CAMERA END-TO-END PIPELINE TEST")
    print("=" * 65)

    # 1. Initialize models
    print("[1/5] Initializing MediaPipe FaceLandmarker...")
    model_path = str(PROJECT_ROOT / "models" / "face_landmarker.task")
    landmarker = initialize_landmarker(model_path)
    assert landmarker is not None, "Failed to initialize MediaPipe FaceLandmarker"
    print("      -> MediaPipe initialized.")

    print("[2/5] Initializing MobileNetV2 Distraction Classifier...")
    classifier_path = str(PROJECT_ROOT / "models" / "driver_distraction_mobilenetv2.keras")
    classifier = DistractionClassifier(classifier_path, cadence=3)
    ok = classifier.load()
    assert ok, f"Failed to load MobileNetV2: {classifier.error}"
    print(f"      -> MobileNetV2 initialized ({len(classifier.model.output_shape)} dims, {classifier.model.output_shape[-1]} classes).")

    print("[3/5] Initializing YOLOv8n Phone Detector...")
    phone_model_path = str(PROJECT_ROOT / "models" / "yolov8n.pt")
    phone_detector = PhoneDetector(phone_model_path, cadence=2)
    phone_detector.start_background()
    print("      -> YOLOv8n background inference worker started.")

    print(f"[4/5] Opening hardware camera device {camera_index}...")
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    assert cap.isOpened(), f"Could not open camera {camera_index}"
    print(f"      -> Camera {camera_index} opened successfully.")

    print(f"[5/5] Streaming and evaluating {num_frames} live frames...")
    frame_latencies = []
    detections_summary = {
        "faces_detected": 0,
        "phones_detected": 0,
        "distractions_detected": 0,
    }

    try:
        for i in range(1, num_frames + 1):
            t0 = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"      [Warning] Frame {i}: read failed, retrying...")
                time.sleep(0.02)
                continue

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)

            face_detected = len(result.face_landmarks) > 0
            if face_detected:
                detections_summary["faces_detected"] += 1

            ear_avg, mar_val = 0.0, 0.0
            pose = None
            head_dir = "NO_FACE"

            if face_detected:
                lm = result.face_landmarks[0]
                def to_px(idx):
                    pt = lm[idx]
                    return np.array([pt.x * w, pt.y * h], dtype=np.float32)

                r_pts = np.array([to_px(j) for j in RIGHT_EYE_INDICES])
                l_pts = np.array([to_px(j) for j in LEFT_EYE_INDICES])
                ear_avg = (calculate_ear(r_pts) + calculate_ear(l_pts)) / 2.0

                p_c_l = to_px(MOUTH_CORNER_LEFT)
                p_c_r = to_px(MOUTH_CORNER_RIGHT)
                p_top_c = to_px(UPPER_LIP_CENTER)
                p_bot_c = to_px(LOWER_LIP_CENTER)
                p_top_l = to_px(UPPER_LIP_LEFT)
                p_bot_l = to_px(LOWER_LIP_LEFT)
                p_top_r = to_px(UPPER_LIP_RIGHT)
                p_bot_r = to_px(LOWER_LIP_RIGHT)
                mar_val = calculate_mar(p_c_l, p_c_r, p_top_c, p_bot_c, p_top_l, p_bot_l, p_top_r, p_bot_r)

                pose = estimate_head_pose(lm, w, h)
                head_dir = classify_head_direction(pose)

            # MobileNetV2 distraction classification
            dist_res = classifier.predict(frame)
            if dist_res.get("status") == "DISTRACTION_DETECTED":
                detections_summary["distractions_detected"] += 1

            # YOLOv8 non-blocking phone detection
            phone_res = phone_detector.submit_frame(frame)
            if phone_res.get("phone_detected", False):
                detections_summary["phones_detected"] += 1

            dt = (time.time() - t0) * 1000.0
            frame_latencies.append(dt)

            if i % 5 == 0 or i == 1:
                pred_label = dist_res.get("predicted_class", "—")
                pred_status = dist_res.get("status", "—")
                phone_st = phone_res.get("phone_detection_status", "—")
                print(f"  Frame {i:02d}/{num_frames}: {dt:5.1f}ms | Face: {str(face_detected):5s} | EAR: {ear_avg:.3f} | MAR: {mar_val:.3f} | Head: {head_dir:12s} | Distraction: {pred_label} ({pred_status}) | Phone: {phone_st}")

    finally:
        print("\nCleaning up resources...")
        cap.release()
        phone_detector.stop_background()
        landmarker.close()
        print("Camera device and workers successfully released.")

    avg_dt = np.mean(frame_latencies) if frame_latencies else 0.0
    effective_fps = (1000.0 / avg_dt) if avg_dt > 0 else 0.0
    print("-" * 65)
    print(f"RESULTS SUMMARY:")
    print(f"  Total frames processed: {len(frame_latencies)}/{num_frames}")
    print(f"  Average frame loop latency: {avg_dt:.1f} ms")
    print(f"  Effective throughput: {effective_fps:.1f} FPS")
    print(f"  Face detected frames: {detections_summary['faces_detected']}/{len(frame_latencies)}")
    print(f"  Phone detected frames: {detections_summary['phones_detected']}/{len(frame_latencies)}")
    print(f"  Distraction flag frames: {detections_summary['distractions_detected']}/{len(frame_latencies)}")
    print("=" * 65)
    return True


if __name__ == "__main__":
    success = run_live_test(num_frames=25)
    sys.exit(0 if success else 1)
