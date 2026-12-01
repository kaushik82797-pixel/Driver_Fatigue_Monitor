"""Evaluate a saved classifier on a held-out driver-wise validation split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from training.config import (CLASS_NAMES, DEFAULT_MODEL_PATH, IMG_SIZE, SPLIT_SEED,
                                 VALIDATION_FRACTION)
    from training.train_model import build_datasets
    from training.validate_and_prep import stratified_driver_wise_split, validate_dataset
except ImportError:
    from config import CLASS_NAMES, DEFAULT_MODEL_PATH, IMG_SIZE, SPLIT_SEED, VALIDATION_FRACTION
    from train_model import build_datasets
    from validate_and_prep import stratified_driver_wise_split, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    parser.add_argument("--max-validation-images", type=int, default=None,
                        help="Optional deterministic sample for a quick evaluation smoke run.")
    parser.add_argument("--plot-path", type=Path,
                        default=Path(__file__).parent / "outputs" / "confusion_matrix.png")
    parser.add_argument("--validation-subjects", default=None,
                        help="Comma-separated held-out drivers. Defaults to the baseline fold when available.")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs" / "validation_metrics.json")
    args = parser.parse_args()
    if not args.model_path.is_file():
        parser.error(f"Model file not found: {args.model_path}. Train it first with training/train_model.py")
    try:
        records = validate_dataset()
        validation_subjects = ([subject.strip() for subject in args.validation_subjects.split(",") if subject.strip()]
                               if args.validation_subjects else None)
        _, validation_records = stratified_driver_wise_split(
            records, args.validation_fraction, args.seed, validation_subjects=validation_subjects
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    import numpy as np
    if args.max_validation_images is not None:
        if args.max_validation_images < 1:
            parser.error("--max-validation-images must be positive")
        import random
        validation_records = sorted(
            random.Random(args.seed + 1).sample(validation_records,
                min(args.max_validation_images, len(validation_records))),
            key=lambda record: str(record.path),
        )
    import tensorflow as tf
    model = tf.keras.models.load_model(args.model_path)
    _, validation_data = build_datasets(validation_records, validation_records, args.batch_size, args.seed)
    # Build the model output from exactly one pass over the validation batches.
    y_true, y_prob = [], []
    for images, labels in validation_data:
        y_prob.append(model.predict_on_batch(images))
        y_true.append(labels.numpy())
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    y_pred = np.argmax(y_prob, axis=1)
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    np.add.at(confusion, (y_true, y_pred), 1)
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1_score": f1,
                           "support": int(confusion[index, :].sum())}
    total = len(y_true)
    accuracy = float((y_true == y_pred).mean())
    macro = {key: float(np.mean([row[key] for row in per_class.values()]))
             for key in ("precision", "recall", "f1_score")}
    report = {
        "evaluation_type": ("sampled driver-wise validation smoke check; not Kaggle test-set performance"
                            if args.max_validation_images is not None
                            else "driver-wise validation; not Kaggle test-set performance"),
        "model_path": str(args.model_path), "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "validation_images": total,
        "validation_drivers": sorted({record.subject for record in validation_records}),
        "accuracy": accuracy,
        "macro_precision": macro["precision"], "macro_recall": macro["recall"], "macro_f1_score": macro["f1_score"],
        "per_class": per_class,
        "classification_report": per_class,
        "confusion_matrix": confusion.tolist(),
        "class_names": CLASS_NAMES,
    }
    training_metadata = history_path_data(args.model_path)
    if training_metadata:
        report["training_metadata"] = training_metadata
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        fig, axis = plt.subplots(figsize=(10, 8))
        image = axis.imshow(confusion, cmap="Blues")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
        axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title("Driver-wise validation confusion matrix")
        threshold = confusion.max() / 2 if confusion.size else 0
        for row in range(confusion.shape[0]):
            for column in range(confusion.shape[1]):
                axis.text(column, row, str(confusion[row, column]), ha="center", va="center",
                          color="white" if confusion[row, column] > threshold else "black", fontsize=8)
        fig.tight_layout()
        args.plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot_path, dpi=160)
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable; skipped confusion matrix image.")
    print("RESULTS: DRIVER-WISE VALIDATION (not Kaggle test-set results)")
    print(f"Accuracy: {accuracy:.4f}; macro precision: {macro['precision']:.4f}; "
          f"macro recall: {macro['recall']:.4f}; macro F1: {macro['f1_score']:.4f}")
    print(f"Saved full class report and confusion matrix to {args.output}; plot: {args.plot_path}")
    return 0


def history_path_data(_model_path: Path) -> dict:
    """Load adjacent training metadata when evaluation follows a training run."""
    history_path = Path(__file__).parent / "outputs" / "training_history.json"
    try:
        return json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


if __name__ == "__main__":
    raise SystemExit(main())
