import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config import CLASS_NAMES, CLASS_TO_INDEX, CLASSES
from training.validate_and_prep import ImageRecord, driver_wise_split, validate_dataset
from training.train_model import make_class_weights


def test_class_mapping_order():
    assert list(CLASSES) == [f"c{i}" for i in range(10)]
    assert CLASS_TO_INDEX["c0"] == 0
    assert CLASS_TO_INDEX["c9"] == 9
    assert len(CLASS_NAMES) == 10


def test_driver_split_reproducible_and_disjoint():
    records = [ImageRecord(f"p{driver:02}", f"c{cls}", Path(f"c{cls}/image.jpg"))
               for driver in range(1, 6) for cls in range(10)]
    train_a, val_a = driver_wise_split(records, 0.2, 31)
    train_b, val_b = driver_wise_split(records, 0.2, 31)
    assert train_a == train_b and val_a == val_b
    assert {r.subject for r in train_a}.isdisjoint({r.subject for r in val_a})
    assert {r.class_id for r in val_a} == set(CLASSES)


def test_balanced_driver_split_uses_saved_baseline_validation_drivers():
    records = [ImageRecord(subject, class_id, Path(subject) / class_id / "sample.jpg")
               for subject in ("p021", "p035", "p056", "p061", "p081", "p002", "p012")
               for class_id in CLASSES]
    train, validation = __import__("training.validate_and_prep", fromlist=["stratified_driver_wise_split"]).stratified_driver_wise_split(records)
    assert {r.subject for r in validation} == {"p021", "p035", "p056", "p061", "p081"}
    assert {r.subject for r in train}.isdisjoint({r.subject for r in validation})


def test_class_weights_use_training_fold_counts_and_are_capped():
    records = [ImageRecord("p1", "c0", Path("safe.jpg")) for _ in range(90)]
    records += [ImageRecord("p2", f"c{i}", Path(f"{i}.jpg")) for i in range(1, 10)]
    weights = make_class_weights(records)
    assert weights[0] < weights[1]
    assert max(weights.values()) == 3.0
    assert make_class_weights(records, mode="none") is None


def test_dataset_validation_detects_missing_image(tmp_path):
    data = tmp_path / "imgs"
    for class_id in CLASSES:
        (data / "train" / class_id).mkdir(parents=True)
    annotations = tmp_path / "driver_imgs_list.csv"
    with annotations.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject", "classname", "img"])
        writer.writeheader()
        for class_id in CLASSES:
            writer.writerow({"subject": "driver1", "classname": class_id, "img": f"{class_id}.jpg"})
            (data / "train" / class_id / f"{class_id}.jpg").touch()
    # Add a second subject because driver-wise train/validation needs at least two.
    with annotations.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject", "classname", "img"])
        for class_id in CLASSES:
            writer.writerow({"subject": "driver2", "classname": class_id, "img": f"second_{class_id}.jpg"})
            (data / "train" / class_id / f"second_{class_id}.jpg").touch()
    assert len(validate_dataset(data, annotations)) == 20
    (data / "train" / "c0" / "second_c0.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        validate_dataset(data, annotations)
