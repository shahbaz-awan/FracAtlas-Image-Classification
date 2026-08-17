"""
Train the FracAtlas fracture classifier.

    python -m src.train --dataset-root FracAtlas/images --output-dir checkpoints

Fixes applied relative to the ~11 prior training script attempts in
archive/ (none of which ever completed a full run - see the log crashes
and README for details):

  1. No non-ASCII characters in print() - the original scripts crashed with
     UnicodeEncodeError under Windows' cp1252 console encoding the moment
     output was piped/redirected (which is how every one of them was run).
  2. class_weight='balanced' - the dataset is ~4.7:1 imbalanced
     (717 fractured vs 3366 non-fractured). Without this, the model
     collapses to predicting the majority class - which is exactly what
     happened in the one run that did complete (see notebooks/exploration.ipynb).
  3. Fixed random seeds throughout, for reproducibility.
"""
import argparse
import json
import os
import random

import numpy as np


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)


def build_augmentation(img_size: int):
    from tensorflow import keras
    from tensorflow.keras import layers
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(10 / 360),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
    ], name="augmentation")


def make_dataset(paths, labels, img_size, batch_size, augment, shuffle):
    import tensorflow as tf

    # PIL.Image.verify() (used by prepare_dataset.py) does not catch every
    # truncated JPEG that tf.io.decode_jpeg rejects outright - a handful of
    # files in this dataset decode fine with PIL but fail native TF decoding.
    # Keep the fast native decode path (a Python-level PIL loader here would
    # cost minutes per epoch), and drop the rare bad file at the per-element
    # level via ignore_errors() - applied before batching, so one corrupt
    # image only costs one sample, not its whole batch.
    def _load(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, [img_size, img_size])
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels.astype("float32")))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ignore_errors()
    ds = ds.batch(batch_size)

    if augment:
        aug = build_augmentation(img_size)
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    return ds.prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description="Train the FracAtlas fracture classifier.")
    parser.add_argument("--dataset-root", default="FracAtlas/images")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)

    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight

    from src.data.dataset import load_splits
    from src.models.nasnet_classifier import build_model

    print(f"TensorFlow: {tf.__version__}")
    print(f"Dataset root: {args.dataset_root}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_splits(args.dataset_root, seed=args.seed)
    print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print(f"Train class counts: non-fractured={int((y_train == 0).sum())}  fractured={int((y_train == 1).sum())}")

    class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: class_weights[0], 1: class_weights[1]}
    print(f"Class weights: {class_weight}")

    train_ds = make_dataset(X_train, y_train, args.img_size, args.batch_size, augment=True, shuffle=True)
    val_ds = make_dataset(X_val, y_val, args.img_size, args.batch_size, augment=False, shuffle=False)

    model = build_model(img_size=args.img_size)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, "fracatlas_nasnet.keras")

    callbacks = [
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_auc", mode="max",
                                         save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=args.patience,
                                       restore_best_weights=True, verbose=1),
    ]

    history = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    history_path = os.path.join(args.output_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    print(f"\nTraining complete. Best model: {checkpoint_path}")
    print(f"History saved: {history_path}")
    print(f"Test set held out (never seen during training): {len(X_test)} images")
    print("Run `python -m src.evaluate` next.")


if __name__ == "__main__":
    main()
