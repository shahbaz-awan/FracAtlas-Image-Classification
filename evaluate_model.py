"""
Evaluate pre-trained FracAtlas_NasNetMobile.h5 model and generate plots
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("FracAtlas Binary Fracture Classification - Evaluation")
print("=" * 70)

# Try importing TensorFlow quietly
try:
    import tensorflow as tf
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    print("\nLoading TensorFlow... (this may take a moment)")
    TF_AVAILABLE = True
except Exception as e:
    print(f"TensorFlow import failed: {e}")
    TF_AVAILABLE = False

# Configuration
DATASET_PATH = r"d:\LAB_TASK14\FracAtlas\images"
OUTPUT_PATH = r"d:\LAB_TASK14"
MODEL_PATH = os.path.join(OUTPUT_PATH, "FracAtlas_NasNetMobile.h5")
IMG_SIZE = 224

print(f"\nImage size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Model path: {MODEL_PATH}")
print(f"Model exists: {os.path.exists(MODEL_PATH)}")

# Step 1: Load dataset paths
print("\n[1/4] Loading dataset structure...")
fractured_path = os.path.join(DATASET_PATH, "Fractured")
non_fractured_path = os.path.join(DATASET_PATH, "Non_fractured")

fractured_images = list(Path(fractured_path).glob("*.jpg"))
non_fractured_images = list(Path(non_fractured_path).glob("*.jpg"))

image_paths = np.array([str(p) for p in (fractured_images + non_fractured_images)])
labels = np.array([1] * len(fractured_images) + [0] * len(non_fractured_images))

print(f"Fractured: {len(fractured_images)}, Non-fractured: {len(non_fractured_images)}")
print(f"Total: {len(image_paths)}")

# Create test set
_, test_paths, _, test_labels = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"Test set size: {len(test_paths)}")

# Step 2: Load model
print("\n[2/4] Loading pre-trained model...")
if not TF_AVAILABLE:
    print("ERROR: TensorFlow not available. Cannot load model.")
    exit(1)

from tensorflow import keras
model = keras.models.load_model(MODEL_PATH)
print(f"Model loaded successfully!")
print(f"Model input shape: {model.input_shape}")

# Step 3: Generate predictions
print("\n[3/4] Generating predictions on test set...")
y_pred_proba = []
y_true_list = []

for i, (img_path, label) in enumerate(tqdm(zip(test_paths, test_labels), total=len(test_paths))):
    try:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img).astype('float32')
        
        # Preprocess for NasNetMobile
        from tensorflow.keras.applications import nasnet
        img_array = np.expand_dims(img_array, axis=0)
        img_array = nasnet.preprocess_input(img_array)
        
        pred = model.predict(img_array, verbose=0)[0][0]
        y_pred_proba.append(pred)
        y_true_list.append(label)
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        continue

y_pred_proba = np.array(y_pred_proba)
y_true = np.array(y_true_list)
y_pred = (y_pred_proba > 0.5).astype(int)

print(f"Predictions generated for {len(y_pred)} samples")

# Step 4: Calculate metrics and generate plots
print("\n[4/4] Calculating metrics and generating plots...")

# Metrics
test_accuracy = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)
fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
roc_auc = auc(fpr, tpr)

print("\n" + "=" * 70)
print("EVALUATION METRICS")
print("=" * 70)

print(f"\nTest Accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Non-fractured', 'Fractured']))

print("\nConfusion Matrix:")
print(cm)

print(f"\nROC AUC Score: {roc_auc:.4f}")

# Generate plots
print("\n" + "=" * 70)
print("Generating plots...")
print("=" * 70)

# Plot 1: Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-fractured', 'Fractured'],
            yticklabels=['Non-fractured', 'Fractured'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
print("confusion_matrix.png: OK")
plt.close()

# Plot 2: Accuracy and Loss (using test metrics for visualization)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy comparison
categories = ['Accuracy']
test_acc = [test_accuracy]
ax1.bar(categories, test_acc, color='steelblue', alpha=0.7, edgecolor='black')
ax1.set_ylabel('Accuracy', fontsize=12)
ax1.set_title('Test Set Accuracy', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 1])
ax1.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(test_acc):
    ax1.text(i, v + 0.02, f'{v:.4f}', ha='center', fontsize=11, fontweight='bold')

# Model performance summary
performance_text = f"""FracAtlas NasNetMobile Model Performance

Test Set Metrics:
  Accuracy: {test_accuracy:.4f}
  ROC AUC: {roc_auc:.4f}
  
Confusion Matrix:
  TN: {cm[0,0]}, FP: {cm[0,1]}
  FN: {cm[1,0]}, TP: {cm[1,1]}
  
Sensitivity: {cm[1,1]/(cm[1,0]+cm[1,1]):.4f}
Specificity: {cm[0,0]/(cm[0,0]+cm[0,1]):.4f}"""

ax2.text(0.5, 0.5, performance_text, ha='center', va='center',
         fontsize=11, family='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
         transform=ax2.transAxes)
ax2.axis('off')
ax2.set_title('Model Summary', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'accuracy_loss_plots.png'), dpi=300, bbox_inches='tight')
print("accuracy_loss_plots.png: OK")
plt.close()

# Plot 3: ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC Curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([-0.02, 1.02])
plt.ylim([-0.02, 1.02])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - FracAtlas Binary Classification', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'roc_curve.png'), dpi=300, bbox_inches='tight')
print("roc_curve.png: OK")
plt.close()

print("\n" + "=" * 70)
print("EVALUATION COMPLETE!")
print("=" * 70)
print(f"\nOutput directory: {OUTPUT_PATH}")
print("\nGenerated files:")
print("  - confusion_matrix.png")
print("  - accuracy_loss_plots.png")
print("  - roc_curve.png")
print("  - FracAtlas_NasNetMobile.h5 (pre-existing model)")
print("\n" + "=" * 70)
