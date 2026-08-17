"""
Evaluate a trained checkpoint on the held-out test set.

    python -m src.evaluate --checkpoint checkpoints/fracatlas_nasnet.keras

Scores the exact same test split train.py never trained or validated on
(same random_state, via src.data.dataset.load_splits), and writes:
  assets/confusion_matrix.png
  assets/roc_curve.png
  assets/sample_predictions.png
  checkpoints/metrics.json
"""
import argparse
import json
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Evaluate the FracAtlas fracture classifier.")
    parser.add_argument("--dataset-root", default="FracAtlas/images")
    parser.add_argument("--checkpoint", default="checkpoints/fracatlas_nasnet.keras")
    parser.add_argument("--assets-dir", default="assets")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from tensorflow import keras
    from sklearn.metrics import (
        accuracy_score, precision_recall_fscore_support, roc_auc_score,
        roc_curve, confusion_matrix, classification_report,
    )

    from src.data.dataset import load_splits

    os.makedirs(args.assets_dir, exist_ok=True)

    print(f"Loading model: {args.checkpoint}")
    model = keras.models.load_model(args.checkpoint)

    _, _, _, _, X_test_all, y_test_all = load_splits(args.dataset_root, seed=args.seed)
    print(f"Test set: {len(X_test_all)} images (held out, never seen by the model during training)")

    def load_image(path):
        img = Image.open(path).convert("RGB").resize((args.img_size, args.img_size))
        return np.array(img, dtype="float32")

    print("Running predictions...")
    images_list, y_test_list, paths_list = [], [], []
    skipped = 0
    for path, label in zip(X_test_all, y_test_all):
        try:
            images_list.append(load_image(path))
            y_test_list.append(label)
            paths_list.append(path)
        except Exception:
            skipped += 1
    if skipped:
        print(f"Skipped {skipped} unreadable/truncated image(s) in the test set.")

    images = np.stack(images_list)
    y_test = np.array(y_test_list)
    y_prob = model.predict(images, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    # --- Metrics ---
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC AUC:  {roc_auc:.4f}")
    print("\nPer-class:")
    print(f"  Non-fractured  precision={precision[0]:.4f}  recall={recall[0]:.4f}  f1={f1[0]:.4f}  n={support[0]}")
    print(f"  Fractured      precision={precision[1]:.4f}  recall={recall[1]:.4f}  f1={f1[1]:.4f}  n={support[1]}")
    print("\nConfusion matrix:")
    print(cm)
    print("\n" + classification_report(y_test, y_pred, target_names=["Non-fractured", "Fractured"], digits=4))

    metrics = {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "precision": {"non_fractured": precision[0], "fractured": precision[1]},
        "recall": {"non_fractured": recall[0], "fractured": recall[1]},
        "f1": {"non_fractured": f1[0], "fractured": f1[1]},
        "support": {"non_fractured": int(support[0]), "fractured": int(support[1])},
        "confusion_matrix": cm.tolist(),
    }
    metrics_path = os.path.join(os.path.dirname(args.checkpoint) or ".", "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved: {metrics_path}")

    # --- Confusion matrix plot ---
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Non-fractured", "Fractured"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Non-fractured", "Fractured"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix - Test Set")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14, fontweight="bold")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(args.assets_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # --- ROC curve plot ---
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve - Test Set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.assets_dir, "roc_curve.png"), dpi=200)
    plt.close(fig)

    # --- Sample predictions (correct + incorrect) ---
    rng = np.random.default_rng(args.seed)
    correct_frac = np.where((y_pred == y_test) & (y_test == 1))[0]
    correct_non = np.where((y_pred == y_test) & (y_test == 0))[0]
    wrong_frac = np.where((y_pred != y_test) & (y_test == 1))[0]   # missed fractures
    wrong_non = np.where((y_pred != y_test) & (y_test == 0))[0]    # false alarms

    def pick(idx_array, n):
        if len(idx_array) == 0:
            return []
        return rng.choice(idx_array, size=min(n, len(idx_array)), replace=False).tolist()

    sample_idx = pick(correct_frac, 2) + pick(correct_non, 2) + pick(wrong_frac, 1) + pick(wrong_non, 1)
    if sample_idx:
        n = len(sample_idx)
        fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.0))
        if n == 1:
            axes = [axes]
        for ax, idx in zip(axes, sample_idx):
            ax.imshow(images[idx].astype("uint8"))
            true_label = "Fractured" if y_test[idx] == 1 else "Non-fractured"
            pred_label = "Fractured" if y_pred[idx] == 1 else "Non-fractured"
            correct = y_test[idx] == y_pred[idx]
            color = "green" if correct else "red"
            ax.set_title(f"True: {true_label}\nPred: {pred_label} ({y_prob[idx]:.2f})",
                         color=color, fontsize=9)
            ax.axis("off")
        fig.suptitle("Sample predictions (green = correct, red = incorrect)", y=1.02)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(os.path.join(args.assets_dir, "sample_predictions.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Sample predictions saved: {os.path.join(args.assets_dir, 'sample_predictions.png')}")
    else:
        print("No samples available for the sample-predictions grid.")

    print(f"\nAll assets written to {args.assets_dir}/")


if __name__ == "__main__":
    main()
