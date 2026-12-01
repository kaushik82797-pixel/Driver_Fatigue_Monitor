"""
Official YOLOv8 Pretrained Model Download Script
Driver Fatigue & Distraction Safety Monitor

Downloads the official pretrained YOLOv8n (nano) model weights from the
Ultralytics GitHub release asset repository into `models/yolov8n.pt`.

Usage:
    python scripts/download_yolo_model.py
    python scripts/download_yolo_model.py --force
"""

import sys
import os
import argparse
import urllib.request
import pathlib

# Ensure project root
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TARGET_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"

# Official Ultralytics YOLOv8 release asset URLs
PRIMARY_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
FALLBACK_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
EXPECTED_MIN_BYTES = 5_000_000  # yolov8n.pt is typically ~6.2 MB


def download_yolo_model(target_path: str = None, force: bool = False) -> bool:
    """
    Downloads official YOLOv8n weights cleanly without blocking application startup.
    """
    dest = pathlib.Path(target_path) if target_path else DEFAULT_TARGET_PATH

    if dest.is_file() and not force:
        size = dest.stat().st_size
        if size >= EXPECTED_MIN_BYTES:
            print(f"[OK] YOLOv8 model already exists at: {dest} ({size / (1024 * 1024):.2f} MB)")
            return True
        else:
            print(f"[!] Existing model file is incomplete ({size} bytes). Re-downloading...")

    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = dest.with_suffix(".tmp")

    urls = [PRIMARY_URL, FALLBACK_URL]
    download_success = False

    for url in urls:
        print(f"[*] Downloading YOLOv8n weights from: {url}")
        print(f"[*] Target destination: {dest}")

        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100.0, downloaded * 100.0 / total_size)
                mb_down = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                sys.stdout.write(f"\r    -> {mb_down:.2f} MB / {mb_total:.2f} MB ({percent:.1f}%)")
                sys.stdout.flush()

        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [("User-Agent", "Mozilla/5.0")]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, str(temp_dest), reporthook=progress_hook)
            sys.stdout.write("\n")

            if temp_dest.is_file() and temp_dest.stat().st_size >= EXPECTED_MIN_BYTES:
                if dest.is_file():
                    dest.unlink()
                temp_dest.rename(dest)
                size_mb = dest.stat().st_size / (1024 * 1024)
                print(f"[SUCCESS] Successfully downloaded YOLOv8n model: {dest} ({size_mb:.2f} MB)")
                download_success = True
                break
            else:
                print(f"[!] Downloaded file from {url} is smaller than expected.")
                if temp_dest.is_file():
                    temp_dest.unlink()
        except Exception as exc:
            print(f"\n[!] Failed to download from {url}: {exc}")
            if temp_dest.is_file():
                temp_dest.unlink()

    return download_success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download official YOLOv8n pretrained weights.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if file exists")
    parser.add_argument("--output", type=str, default=None, help="Custom output file path")
    args = parser.parse_args()

    ok = download_yolo_model(target_path=args.output, force=args.force)
    sys.exit(0 if ok else 1)
