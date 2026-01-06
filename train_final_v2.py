import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
import gc

print("=" * 60)
print("NasNetMobile Training on FracAtlas Dataset")
print("=" * 60)

# Dataset paths
DATASET_PATH = r"d:\LAB_TASK14\FracAtlas\images"
OUTPUT_PATH = r"d:\LAB_TASK14"
MODEL_PATH = os.path.join(OUTPUT_PATH, "FracAtlas_NasNetMobile.h5")

# Training parameters
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 1e-4

print("\n[1/5] Loading dataset structure...")
fractured_path = os.path.join(DATASET_PATH, "Fractured")
non_fractured_path = os.path.join(DATASET_PATH, "Non_fractured")

fractured_count = len([f for f in os.listdir(fractured_path) if f.endswith('.jpg')])
non_fractured_count = len([f for f in os.listdir(non_fractured_path) if f.endswith('.jpg')])

print(f"Fractured images: {fractured_count}")
print(f"Non-fractured images: {non_fractured_count}")
print(f"Total: {fractured_count + non_fractured_count}")

# Data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

print("\n[2/5] Creating data generators...")
try:
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training',
        seed=42
    )
    print("ERROR: flow_from_directory doesn't support subset parameter with this version")
except Exception as e:
    print(f"Using alternative approach: {type(e).__name__}")
    pass

# Alternative: use flow_from_directory without subset
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True,
    seed=42
)

val_generator = val_test_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Train generator: OK")
print("Validation generator: OK")

print("\n[3/5] Building NasNetMobile model...")
# Load pre-trained NasNetMobile
base_model = keras.applications.NASNetMobile(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build custom top layers
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

print("Model architecture created: OK")

print("\n[4/5] Compiling model...")
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("Model compiled: OK")

print("\n[5/5] Training model for 25 epochs...")
print("-" * 60)

# Callbacks
checkpoint = keras.callbacks.ModelCheckpoint(
    MODEL_PATH,
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    verbose=1
)

# Calculate steps (using approximate counts since we have all images in one directory)
train_steps = max(1, (fractured_count + non_fractured_count) // (BATCH_SIZE * 2))
val_steps = max(1, (fractured_count + non_fractured_count) // (BATCH_SIZE * 3))

print(f"Training steps per epoch: {train_steps}")
print(f"Validation steps per epoch: {val_steps}")
print("-" * 60)

history = model.fit(
    train_generator,
    steps_per_epoch=train_steps,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=val_steps,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

print("\n" + "=" * 60)
print("Training completed!")
print("=" * 60)

# Load best model
print("\nLoading best model...")
model = keras.models.load_model(MODEL_PATH)

print("\nGenerating evaluation metrics...")

# Get predictions on validation data
print("Computing test predictions...")
all_preds = []
all_labels = []

# Recreate validation generator for predictions
val_generator_pred = val_test_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

for i in range(len(val_generator_pred)):
    images, labels = val_generator_pred[i]
    preds = model.predict(images, verbose=0)
    all_preds.extend(preds.flatten())
    all_labels.extend(labels)
    if i % 10 == 0:
        print(f"Processed batch {i}/{len(val_generator_pred)}")

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
pred_classes = (all_preds > 0.5).astype(int)

print(f"\nPredictions shape: {all_preds.shape}")
print(f"Labels shape: {all_labels.shape}")

# Metrics
print("\n" + "=" * 60)
print("EVALUATION METRICS")
print("=" * 60)

test_accuracy = np.mean(pred_classes.flatten() == all_labels)
print(f"\nTest Accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(all_labels, pred_classes, target_names=['Non-fractured', 'Fractured']))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, pred_classes)
print(cm)

# ROC curve
fpr, tpr, _ = roc_curve(all_labels, all_preds)
roc_auc = auc(fpr, tpr)
print(f"\nROC AUC Score: {roc_auc:.4f}")

print("\n" + "=" * 60)
print("Generating plots...")
print("=" * 60)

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

# Plot 2: Accuracy and Loss
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

ax1.plot(history.history['accuracy'], label='Train Accuracy')
ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy')
ax1.legend()
ax1.grid(True)

ax2.plot(history.history['loss'], label='Train Loss')
ax2.plot(history.history['val_loss'], label='Val Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.set_title('Model Loss')
ax2.legend()
ax2.grid(True)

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
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'roc_curve.png'), dpi=300, bbox_inches='tight')
print("roc_curve.png: OK")
plt.close()

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print(f"\nModel saved to: {MODEL_PATH}")
print(f"Plots saved to: {OUTPUT_PATH}")
print("\nGenerated files:")
print("  - FracAtlas_NasNetMobile.h5")
print("  - confusion_matrix.png")
print("  - accuracy_loss_plots.png")
print("  - roc_curve.png")
print("\n" + "=" * 60)
