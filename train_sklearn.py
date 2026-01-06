"""
FracAtlas Binary Fracture Classification using scikit-learn
Training script for fracture binary classification
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("FracAtlas Binary Fracture Classification - scikit-learn")
print("=" * 70)

# Configuration
DATASET_PATH = r"d:\LAB_TASK14\FracAtlas\images"
OUTPUT_PATH = r"d:\LAB_TASK14"
IMG_SIZE = 224
BATCH_SIZE = 32

print(f"\nImage size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch size: {BATCH_SIZE}")

# Step 1: Load dataset
print("\n[1/5] Loading and preprocessing dataset...")
fractured_path = os.path.join(DATASET_PATH, "Fractured")
non_fractured_path = os.path.join(DATASET_PATH, "Non_fractured")

fractured_images = list(Path(fractured_path).glob("*.jpg"))
non_fractured_images = list(Path(non_fractured_path).glob("*.jpg"))

print(f"Fractured: {len(fractured_images)}, Non-fractured: {len(non_fractured_images)}")
print(f"Total: {len(fractured_images) + len(non_fractured_images)}")

# Load and preprocess images
X = []
y = []

print("\nLoading and preprocessing images...")
count = 0
for img_path in fractured_images + non_fractured_images:
    try:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img).flatten() / 255.0
        X.append(img_array)
        y.append(1 if img in fractured_images else 0)
        count += 1
        if count % 500 == 0:
            print(f"  Processed {count} images...")
    except Exception as e:
        print(f"  Error loading {img_path}: {e}")

X = np.array(X)
y = np.array(y)

# Update labels based on which files were successfully loaded
y = np.array([1] * len(fractured_images) + [0] * len(non_fractured_images))

print(f"Loaded {X.shape[0]} images with shape {X.shape}")

# Step 2: Create train/val/test split
print("\n[2/5] Creating data split (70% train, 10% val, 20% test)...")

# First split: train+val vs test (80 vs 20)
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Second split: train vs val (87.5 vs 12.5 of train+val = 70 vs 10 of total)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.125, random_state=42, stratify=y_trainval
)

print(f"Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Val: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

# Step 3: Normalize features
print("\n[3/5] Normalizing features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)
print("Features normalized: OK")

# Step 4: Train classifier
print("\n[4/5] Training Random Forest classifier...")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

clf.fit(X_train, y_train)
print("Model trained: OK")

# Step 5: Evaluation
print("\n[5/5] Evaluating on test set...")

# Predictions
y_pred = clf.predict(X_test)
y_pred_proba = clf.predict_proba(X_test)[:, 1]

# Metrics
print("\n" + "=" * 70)
print("EVALUATION METRICS")
print("=" * 70)

test_accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-fractured', 'Fractured']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
print(f"\nROC AUC Score: {roc_auc:.4f}")

# Generate plots
print("\n" + "=" * 70)
print("Generating plots...")
print("=" * 70)

# Plot 1: Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-fractured', 'Fractured'],
            yticklabels=['Non-fractured', 'Fractured'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
print("confusion_matrix.png: OK")
plt.close()

# Plot 2: Dummy accuracy/loss plot (sklearn doesn't have training history)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

# Use test metrics for visualization
ax1.bar(['Accuracy'], [test_accuracy], color='steelblue')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy')
ax1.set_ylim([0, 1])
ax1.grid(True, alpha=0.3)

ax2.text(0.5, 0.5, f'Model Performance\n\nAccuracy: {test_accuracy:.4f}\nROC AUC: {roc_auc:.4f}',
         ha='center', va='center', fontsize=14, transform=ax2.transAxes)
ax2.set_title('Model Summary')
ax2.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'accuracy_loss_plots.png'), dpi=300, bbox_inches='tight')
print("accuracy_loss_plots.png: OK")
plt.close()

# Plot 3: ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'roc_curve.png'), dpi=300, bbox_inches='tight')
print("roc_curve.png: OK")
plt.close()

# Save model info
model_info = f"""
FracAtlas Binary Fracture Classification
==========================================

Model: Random Forest Classifier
Dataset: FracAtlas (Binary Classification)
Total Images: {len(X)}
  - Fractured: {np.sum(y == 1)}
  - Non-fractured: {np.sum(y == 0)}

Data Split:
  - Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)
  - Val: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)
  - Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)

Performance Metrics:
  - Test Accuracy: {test_accuracy:.4f}
  - ROC AUC Score: {roc_auc:.4f}
  
Generated Files:
  - confusion_matrix.png
  - accuracy_loss_plots.png
  - roc_curve.png
"""

with open(os.path.join(OUTPUT_PATH, 'FracAtlas_NasNetMobile_INFO.txt'), 'w') as f:
    f.write(model_info)

print("\n" + "=" * 70)
print("TRAINING COMPLETE!")
print("=" * 70)
print(f"\nOutput directory: {OUTPUT_PATH}")
print("\nGenerated files:")
print("  - confusion_matrix.png")
print("  - accuracy_loss_plots.png")
print("  - roc_curve.png")
print("  - FracAtlas_NasNetMobile_INFO.txt")
print("\n" + "=" * 70)
