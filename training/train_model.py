"""Train a driver-wise validated MobileNetV2 State Farm classifier."""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:
    from training.config import (BATCH_SIZE, CHECKPOINT_PATH, CLASS_NAMES, DATASET_DIR,
                                 DEFAULT_MODEL_PATH, HISTORY_DIR, IMG_SIZE, MODELS_DIR,
                                 SPLIT_SEED, VALIDATION_FRACTION, VALIDATION_SUBJECTS)
    from training.validate_and_prep import ImageRecord, stratified_driver_wise_split, validate_dataset
except ImportError:
    from config import (BATCH_SIZE, CHECKPOINT_PATH, CLASS_NAMES, DATASET_DIR,
                        DEFAULT_MODEL_PATH, HISTORY_DIR, IMG_SIZE, MODELS_DIR,
                        SPLIT_SEED, VALIDATION_FRACTION, VALIDATION_SUBJECTS)
    from validate_and_prep import ImageRecord, stratified_driver_wise_split, validate_dataset


def build_datasets(train_records: list[ImageRecord], validation_records: list[ImageRecord],
                   batch_size: int, seed: int, augmentation: str = "balanced"):
    """Build efficient tf.data pipelines; augmentation only applies to training."""
    import tensorflow as tf

    def arrays(records):
        return ([str(record.path) for record in records],
                [int(record.class_id[1:]) for record in records])

    train_paths, train_labels = arrays(train_records)
    val_paths, val_labels = arrays(validation_records)
    autotune = tf.data.AUTOTUNE

    def decode(path, label, augment=False):
        encoded = tf.io.read_file(path)
        image = tf.io.decode_jpeg(encoded, channels=3)
        image = tf.image.resize(image, IMG_SIZE, antialias=True)
        image = tf.cast(image, tf.float32)  # MobileNetV2 preprocess_input expects [0,255].
        if augment:
            image = tf.image.random_flip_left_right(image, seed=seed)
            image = tf.image.random_brightness(image, max_delta=16.0, seed=seed)
            image = tf.image.random_contrast(image, lower=0.85, upper=1.15, seed=seed)
            if augmentation == "balanced":
                # Mild geometric variation helps camera framing differences without
                # cropping out hands or posture cues that distinguish these classes.
                image = tf.image.resize_with_crop_or_pad(image, 232, 232)
                image = tf.image.random_crop(image, (*IMG_SIZE, 3), seed=seed)
                image = tf.image.rot90(image, k=tf.random.uniform([], minval=0, maxval=4,
                                                                      dtype=tf.int32, seed=seed))
                image = tf.image.resize(image, IMG_SIZE, antialias=True)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, label

    train = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    train = train.shuffle(len(train_paths), seed=seed, reshuffle_each_iteration=True)
    train = train.map(lambda x, y: decode(x, y, True), num_parallel_calls=autotune)
    train = train.batch(batch_size).prefetch(autotune)
    validation = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    validation = validation.map(lambda x, y: decode(x, y, False), num_parallel_calls=autotune)
    validation = validation.batch(batch_size).prefetch(autotune)
    return train, validation


def build_model(input_shape: tuple[int, int, int] = (224, 224, 3),
                pretrained: bool = True, fine_tune_layers: int = 0,
                learning_rate: float = 1e-3):
    """Construct MobileNetV2 transfer learning model with explicit weight handling."""
    import tensorflow as tf

    weights = "imagenet" if pretrained else None
    try:
        base = tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights=weights
        )
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                "Could not load MobileNetV2 ImageNet weights. Check internet access/cache, "
                "or rerun with --weights none to train from random initialization. "
                f"Original error: {exc}"
            ) from exc
        raise
    # Stage 1 is feature extraction. If requested, stage 2 selectively unfreezes
    # the top layers while keeping BatchNorm frozen for stable small-data updates.
    base.trainable = False
    inputs = tf.keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="state_farm_mobilenetv2")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.backbone = base
    return model


def make_class_weights(records: list[ImageRecord], mode: str = "balanced",
                       max_weight: float = 3.0) -> dict[int, float] | None:
    """Calculate capped inverse-frequency weights from training records only."""
    if mode == "none":
        return None
    counts = Counter(int(record.class_id[1:]) for record in records)
    if not counts:
        raise ValueError("Cannot calculate class weights from an empty training set")
    total = sum(counts.values())
    number_classes = len(CLASS_NAMES)
    return {class_index: min(max_weight, total / (number_classes * counts[class_index]))
            for class_index in range(number_classes)}


def unfreeze_top_layers(backbone, count: int) -> None:
    """Unfreeze the requested top layers while keeping BatchNorm frozen."""
    if count <= 0:
        return
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = False
    for layer in backbone.layers[-count:]:
        if not isinstance(layer, __import__("tensorflow").keras.layers.BatchNormalization):
            layer.trainable = True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    parser.add_argument("--max-train-images", type=int, default=None,
                        help="Optional deterministic cap for CPU smoke/reduced runs; keeps all drivers split first.")
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--fine-tune-layers", type=int, default=0,
                        help="After head training, unfreeze this many top backbone layers (BatchNorm stays frozen).")
    parser.add_argument("--fine-tune-epochs", type=int, default=5,
                        help="Maximum second-stage epochs when --fine-tune-layers is set.")
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5,
                        help="Low Adam learning rate used for optional backbone fine-tuning.")
    parser.add_argument("--class-weights", choices=("balanced", "none"), default="balanced",
                        help="Use capped inverse-frequency weights calculated from the training fold only.")
    parser.add_argument("--max-class-weight", type=float, default=3.0)
    parser.add_argument("--augmentation", choices=("balanced", "basic", "none"), default="balanced")
    parser.add_argument("--validation-subjects", default=None,
                        help="Comma-separated held-out drivers. Defaults to the baseline fold when available.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--checkpoint-path", type=Path, default=CHECKPOINT_PATH)
    args = parser.parse_args()
    if (args.epochs < 1 or args.batch_size < 1 or args.fine_tune_layers < 0
            or args.fine_tune_epochs < 1 or args.fine_tune_learning_rate <= 0
            or args.max_class_weight < 1):
        parser.error("epochs, batch-size, fine-tune-epochs, and learning rates must be positive; "
                     "fine-tune-layers cannot be negative and max-class-weight must be >= 1")
    try:
        records = validate_dataset()
        validation_subjects = ([subject.strip() for subject in args.validation_subjects.split(",") if subject.strip()]
                               if args.validation_subjects else None)
        train_records, validation_records = stratified_driver_wise_split(
            records, args.validation_fraction, args.seed, validation_subjects=validation_subjects
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.max_train_images:
        if args.max_train_images < 1:
            parser.error("--max-train-images must be positive")
        rng = random.Random(args.seed)
        train_records = sorted(rng.sample(train_records, min(args.max_train_images, len(train_records))),
                               key=lambda record: str(record.path))
        # The reduced mode is for quick smoke runs; full training and evaluation
        # always use the complete driver-wise validation fold.
        validation_records = sorted(
            random.Random(args.seed + 1).sample(validation_records,
                min(max(10, args.max_train_images), len(validation_records))),
            key=lambda record: str(record.path),
        )
    print(f"Training {len(train_records):,} images; validating {len(validation_records):,} images on CPU/GPU as available.", flush=True)
    print(f"Backbone weights requested: {args.weights}. No Kaggle test images are read.")

    import tensorflow as tf
    random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    try:
        physical_gpus = tf.config.list_physical_devices("GPU")
        if physical_gpus:
            for gpu in physical_gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        else:
            tf.config.set_visible_devices([], "GPU")
            print("No TensorFlow GPU detected; using CPU training.", flush=True)
    except RuntimeError:
        # Device initialization may already be complete; TensorFlow selected it.
        pass
    try:
        model = build_model(pretrained=args.weights == "imagenet", fine_tune_layers=args.fine_tune_layers)
    except RuntimeError as exc:
        parser.error(str(exc))
    train_data, validation_data = build_datasets(train_records, validation_records, args.batch_size, args.seed,
                                                  augmentation=args.augmentation)
    class_weights = make_class_weights(train_records, args.class_weights, args.max_class_weight)
    print(f"Class weights: {class_weights if class_weights is not None else 'disabled'}", flush=True)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(args.checkpoint_path), monitor="val_loss",
                                           save_best_only=True, mode="min", verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True,
                                         mode="min", verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2,
                                             min_lr=1e-6, verbose=1),
    ]
    history = model.fit(train_data, validation_data=validation_data, epochs=args.epochs,
                        callbacks=callbacks, verbose=1, shuffle=False, class_weight=class_weights)
    history_parts = [history.history]
    if args.fine_tune_layers:
        unfreeze_top_layers(model.backbone, args.fine_tune_layers)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_learning_rate),
                     loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        fine_tune_callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(args.checkpoint_path), monitor="val_loss",
                                               save_best_only=True, mode="min", verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True,
                                             mode="min", verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=1,
                                                 min_lr=1e-7, verbose=1),
        ]
        fine_history = model.fit(train_data, validation_data=validation_data,
                                 initial_epoch=len(history.epoch),
                                 epochs=len(history.epoch) + args.fine_tune_epochs,
                                 callbacks=fine_tune_callbacks, verbose=1, shuffle=False,
                                 class_weight=class_weights)
        history_parts.append(fine_history.history)
    # Restore the highest validation-accuracy checkpoint for deployment.
    best = tf.keras.models.load_model(args.checkpoint_path)
    best.save(args.model_path)
    # A reduced-data artifact must never be served as a normal trained model.
    smoke_marker = MODELS_DIR / ".training_smoke_only"
    if args.max_train_images is None:
        smoke_marker.unlink(missing_ok=True)
    else:
        smoke_marker.touch()
    history_data = {}
    for part in history_parts:
        for key, values in part.items():
            history_data.setdefault(key, []).extend(float(value) for value in values)
    history_data["train_class_counts"] = dict(Counter(record.class_id for record in train_records))
    history_data["validation_class_counts"] = dict(Counter(record.class_id for record in validation_records))
    history_data["train_subjects"] = sorted({record.subject for record in train_records})
    history_data["validation_subjects"] = sorted({record.subject for record in validation_records})
    history_data["class_weights"] = ({CLASS_NAMES[index]: weight for index, weight in class_weights.items()}
                                      if class_weights else None)
    history_data["augmentation"] = args.augmentation
    history_data["fine_tune_layers"] = args.fine_tune_layers
    history_data["fine_tune_learning_rate"] = args.fine_tune_learning_rate
    history_path = HISTORY_DIR / "training_history.json"
    history_path.write_text(json.dumps(history_data, indent=2), encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, key, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
            axis.plot(history_data.get(key, []), label="train head stage")
            axis.plot(history_data.get(f"val_{key}", []), label="validation head stage")
            if len(history_parts) > 1:
                head_epochs = len(history_parts[0].get(key, []))
                fine_key = f"fine_tune_{key}"
                fine_val_key = f"fine_tune_val_{key}"
                history_data[fine_key] = history_parts[1].get(key, [])
                history_data[fine_val_key] = history_parts[1].get(f"val_{key}", [])
                axis.plot(range(head_epochs, head_epochs + len(history_data[fine_key])),
                          history_data[fine_key], label="fine tune")
                axis.plot(range(head_epochs, head_epochs + len(history_data[fine_val_key])),
                          history_data[fine_val_key], label="fine tune validation")
            axis.set_title(title)
            axis.set_xlabel("Epoch")
            axis.legend()
            axis.grid(alpha=0.2)
        fig.tight_layout()
        history_path.write_text(json.dumps(history_data, indent=2), encoding="utf-8")
        fig.savefig(HISTORY_DIR / "training_curves.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib is unavailable; JSON history was saved without plots.")
    print(f"Saved best validation checkpoint: {args.checkpoint_path}")
    print(f"Saved deployment model: {args.model_path}")
    print(f"Saved training history and curves under {HISTORY_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
