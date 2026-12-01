"""Shared settings for State Farm training and evaluation."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "imgs"
ANNOTATIONS_CSV = BASE_DIR / "datasets" / "driver_imgs_list.csv"
MODELS_DIR = BASE_DIR / "models"
HISTORY_DIR = BASE_DIR / "training" / "outputs"

# Numeric indices are stable and match the folder names and model output order.
CLASSES = {
    "c0": "Safe driving",
    "c1": "Texting right",
    "c2": "Talking on phone right",
    "c3": "Texting left",
    "c4": "Talking on phone left",
    "c5": "Operating radio",
    "c6": "Drinking",
    "c7": "Reaching behind",
    "c8": "Hair and makeup",
    "c9": "Talking to passenger",
}
CLASS_NAMES = list(CLASSES.values())
CLASS_TO_INDEX = {class_id: index for index, class_id in enumerate(CLASSES)}

IMG_SIZE = (224, 224)
BATCH_SIZE = 8  # CPU-friendly default; override with --batch-size.
VALIDATION_FRACTION = 0.2
SPLIT_SEED = 42
# Keep the held-out driver fold fixed so new runs can be compared to saved results.
VALIDATION_SUBJECTS = ("p021", "p035", "p056", "p061", "p081")
DEFAULT_MODEL_PATH = MODELS_DIR / "driver_distraction_mobilenetv2.keras"
CHECKPOINT_PATH = MODELS_DIR / "driver_distraction_best.keras"

