"""Explicitly obtain Ultralytics' official pretrained YOLOv8n weights."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "models" / "yolov8n.pt"


def main() -> int:
    if TARGET.is_file():
        print(f"YOLOv8n weights already exist: {TARGET}")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is missing. Install backend requirements first: "
                         "python -m pip install -r backend/requirements.txt") from exc

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    downloaded = ROOT / "yolov8n.pt"
    previous_cwd = Path.cwd()
    try:
        # Ultralytics resolves/downloads its official named checkpoint in CWD.
        os.chdir(ROOT)
        YOLO("yolov8n.pt")
    finally:
        os.chdir(previous_cwd)
    if not downloaded.is_file():
        raise SystemExit("Ultralytics did not create yolov8n.pt in the project root; "
                         "check network access and its download log.")
    shutil.move(str(downloaded), str(TARGET))
    print(f"Saved official Ultralytics pretrained YOLOv8n weights to: {TARGET}")
    print("The model is configured to detect COCO class 67 (cell phone).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
