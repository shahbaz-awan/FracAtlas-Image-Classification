"""
FracAtlas Binary Classification with NasNetMobile - Fast Version
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import NASNetMobile
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("FracAtlas Binary Classification with NasNetMobile (Fast Version)")
print("="*70)

# Configuration
DATASET_ROOT = r'd:\LAB_TASK14\FracAtlas\images'
IMG_SIZE = 224
BATCH_SIZE = 8  # Very small for memory efficiency
EPOCHS = 5  # Reduced for testing

# Collect paths
fractured_path = os.path.join(DATASET_ROOT, 'Fractured')
non_fractured_path = os.path.join(DATASET_ROOT, 'Non_fractured')

image_paths = []
labels = []

for img in os.listdir(fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(fractured_path, img))
        labels.append(1)

for img in os.listdir(non_fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(non_fractured_path, img))
        labels.append(0)

image_paths = np.array(image_paths)
labels = np.array(labels)

print(f"\nDataset loaded: {len(image_paths)} images")
print(f"Classes: {np.bincount(labels)}")

# Split
X_trainval, X_test, y_trainval, y_test = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1/0.7, random_state=42, stratify=y_trainval
)

print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# Data generators
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1
)

val_gen = ImageDataGenerator(rescale=1./255)

# Create flow from directory
train_flow = train_gen.flow_from_directory(
    DATASET_ROOT,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    classes={'Non_fractured': 0, 'Fractured': 1}
)

val_flow = val_gen.flow_from_directory(
    DATASET_ROOT,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    classes={'Non_fractured': 0, 'Fractured': 1},
    shuffle=False
)

print("\nBuilding model...")
base_model = NASNetMobile(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    weights='imagenet',
    include_top=False
)
base_model.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.applications.nasnet.preprocess_input(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(1, activation='sigmoid')(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=Adam(learning_rate=1e-4), loss='binary_crossentropy', metrics=['accuracy'])

print("Model ready! Training...")

history = model.fit(
    train_flow,
    epochs=EPOCHS,
    validation_data=val_flow,
    callbacks=[
        ModelCheckpoint('FracAtlas_NasNetMobile.h5', save_best_only=True, verbose=1),
        EarlyStopping(patience=3, restore_best_weights=True, verbose=1)
    ],
    verbose=1
)

print("\n✓ Training complete!")
print(f"✓ Model saved as FracAtlas_NasNetMobile.h5")

# Summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"Final Train Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Final Train Loss: {history.history['loss'][-1]:.4f}")
print(f"Final Val Loss: {history.history['val_loss'][-1]:.4f}")

# Plot
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.title('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_history.png', dpi=300)
print("✓ Training history plot saved")

print("="*70)
