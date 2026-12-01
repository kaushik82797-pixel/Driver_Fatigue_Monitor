"""Validate State Farm files and create deterministic subject-wise splits."""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from training.config import (
        ANNOTATIONS_CSV, CLASSES, DATASET_DIR, SPLIT_SEED, VALIDATION_FRACTION, VALIDATION_SUBJECTS,
    )
except ImportError:  # python training/validate_and_prep.py
    from config import ANNOTATIONS_CSV, CLASSES, DATASET_DIR, SPLIT_SEED, VALIDATION_FRACTION, VALIDATION_SUBJECTS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageRecord:
    subject: str
    class_id: str
    path: Path


def load_records(dataset_dir: Path = DATASET_DIR, annotations_csv: Path = ANNOTATIONS_CSV,
                 check_files: bool = True) -> list[ImageRecord]:
    """Read annotations, enforce the expected schema/classes, and resolve images."""
    train_dir = Path(dataset_dir) / "train"
    csv_path = Path(annotations_csv)
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training images folder not found: {train_dir}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    records: list[ImageRecord] = []
    seen: set[tuple[str, str]] = set()
    missing: list[str] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"subject", "classname", "img"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns {sorted(required)}; found {reader.fieldnames}")
        for line, row in enumerate(reader, start=2):
            subject, class_id, filename = (row.get(k, "").strip() for k in ("subject", "classname", "img"))
            if not subject or class_id not in CLASSES or not filename:
                raise ValueError(f"Invalid annotation at CSV line {line}: {row}")
            if Path(filename).name != filename:
                raise ValueError(f"Expected a filename, not a path, at CSV line {line}: {filename}")
            key = class_id, filename
            if key in seen:
                raise ValueError(f"Duplicate annotation for {class_id}/{filename}")
            seen.add(key)
            image_path = train_dir / class_id / filename
            if check_files and not image_path.is_file():
                missing.append(str(image_path))
            records.append(ImageRecord(subject, class_id, image_path))
    if not records:
        raise ValueError(f"No annotations found in {csv_path}")
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} annotated images are missing (examples: {preview})")
    return records


def validate_dataset(dataset_dir: Path = DATASET_DIR, annotations_csv: Path = ANNOTATIONS_CSV,
                     check_files: bool = True) -> list[ImageRecord]:
    """Check train classes and CSV-to-image consistency. Does not inspect test labels."""
    records = load_records(dataset_dir, annotations_csv, check_files=check_files)
    class_counts = Counter(record.class_id for record in records)
    missing_folders = [class_id for class_id in CLASSES if not (Path(dataset_dir) / "train" / class_id).is_dir()]
    if missing_folders:
        raise FileNotFoundError(f"Missing class folders: {', '.join(missing_folders)}")
    empty_classes = [class_id for class_id in CLASSES if class_counts[class_id] == 0]
    if empty_classes:
        raise ValueError(f"Classes without annotated images: {', '.join(empty_classes)}")
    # The train directory should contain no unlabeled image files either.
    if check_files:
        annotated = {(record.class_id, record.path.name) for record in records}
        unlisted = [p for class_id in CLASSES for p in (Path(dataset_dir) / "train" / class_id).iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                    and (class_id, p.name) not in annotated]
        if unlisted:
            raise ValueError(f"Found {len(unlisted)} training images absent from CSV (example: {unlisted[0]})")
    return records


def driver_wise_split(records: Iterable[ImageRecord], validation_fraction: float = VALIDATION_FRACTION,
                      seed: int = SPLIT_SEED) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Split whole subjects into train/validation groups with a fixed seed."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    records = list(records)
    subjects = sorted({record.subject for record in records})
    if len(subjects) < 2:
        raise ValueError("At least two distinct drivers are required for a driver-wise split")
    random.Random(seed).shuffle(subjects)
    validation_count = min(len(subjects) - 1, max(1, round(len(subjects) * validation_fraction)))
    validation_subjects = set(subjects[:validation_count])
    train_records = [record for record in records if record.subject not in validation_subjects]
    validation_records = [record for record in records if record.subject in validation_subjects]
    if {r.subject for r in train_records} & {r.subject for r in validation_records}:
        raise RuntimeError("Driver leakage detected in split")
    if {r.class_id for r in train_records} != set(CLASSES) or {r.class_id for r in validation_records} != set(CLASSES):
        raise ValueError("Split must include every class in both partitions; adjust split seed/fraction")
    return train_records, validation_records


def stratified_driver_wise_split(records: Iterable[ImageRecord], validation_fraction: float = VALIDATION_FRACTION,
                                 seed: int = SPLIT_SEED,
                                 validation_subjects: Iterable[str] | None = None) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Choose held-out drivers to approximate class balance without splitting any driver."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    records = list(records)
    subjects = sorted({record.subject for record in records})
    if len(subjects) < 2:
        raise ValueError("At least two distinct drivers are required for a driver-wise split")
    by_subject = {subject: Counter(r.class_id for r in records if r.subject == subject) for subject in subjects}
    target = Counter(r.class_id for r in records)
    if validation_subjects is None and set(VALIDATION_SUBJECTS).issubset(subjects):
        validation_subjects = VALIDATION_SUBJECTS
    if validation_subjects is not None:
        validation_subjects = set(validation_subjects)
        unknown = validation_subjects - set(subjects)
        if unknown:
            raise ValueError(f"Validation subjects are absent from dataset: {sorted(unknown)}")
        if len(validation_subjects) >= len(subjects):
            raise ValueError("Validation subjects must leave at least one training driver")
        train_records = [record for record in records if record.subject not in validation_subjects]
        validation_records = [record for record in records if record.subject in validation_subjects]
        if ({r.class_id for r in train_records} != set(CLASSES)
                or {r.class_id for r in validation_records} != set(CLASSES)):
            raise ValueError("Fixed validation subjects must cover every class in both partitions")
        return train_records, validation_records

    desired_count = max(1, round(len(subjects) * validation_fraction))
    rng = random.Random(seed)
    # Greedy minimum-distance subset selection across class counts, with a bounded
    # candidate pool; many State Farm drivers have class-skewed sample counts.
    candidates = []
    for _ in range(512):
        order = subjects[:]
        rng.shuffle(order)
        selected = []
        counts = Counter()
        for subject in order[:desired_count]:
            selected.append(subject)
            counts.update(by_subject[subject])
        candidates.append((sum((counts[c] - target[c] * validation_fraction) ** 2 for c in CLASSES), selected))
    validation_subjects = set(min(candidates, key=lambda entry: entry[0])[1])
    train_records = [record for record in records if record.subject not in validation_subjects]
    validation_records = [record for record in records if record.subject in validation_subjects]
    if {r.class_id for r in train_records} != set(CLASSES) or {r.class_id for r in validation_records} != set(CLASSES):
        raise ValueError("Could not select a driver-wise split containing every class; adjust fraction/seed")
    return train_records, validation_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--annotations-csv", type=Path, default=ANNOTATIONS_CSV)
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    try:
        records = validate_dataset(args.dataset_dir, args.annotations_csv)
        train, validation = stratified_driver_wise_split(records, args.validation_fraction, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Validated {len(records):,} labeled training images in {args.dataset_dir}")
    print(f"Drivers: {len({r.subject for r in records})}; train: {len(train):,} images / {len({r.subject for r in train})} drivers; "
          f"validation: {len(validation):,} images / {len({r.subject for r in validation})} drivers")
    for class_id, name in CLASSES.items():
        print(f"  {class_id} {name}: {sum(r.class_id == class_id for r in records):,}")
    print(f"Reproducible driver-wise split verified (seed={args.seed}); Kaggle test images were not used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
