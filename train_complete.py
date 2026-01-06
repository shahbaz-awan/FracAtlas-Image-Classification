"""
FracAtlas Classification with NasNetMobile
Pre-process and validate all images first
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from PIL import Image
import io
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import NASNetMobile
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("FracAtlas Binary Classification with NasNetMobile")
print("="*70)

# Configuration
DATASET_ROOT = r'd:\LAB_TASK14\FracAtlas\images'
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25

print(f"\nTensorFlow version: {tf.__version__}")

# Step 1: Load and validate all images
print("\n1. LOADING AND VALIDATING IMAGES")

fractured_path = os.path.join(DATASET_ROOT, 'Fractured')
non_fractured_path = os.path.join(DATASET_ROOT, 'Non_fractured')

images = []
labels = []

print("Loading Fractured images...")
count = 0
for img_name in os.listdir(fractured_path):
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        try:
            img_path = os.path.join(fractured_path, img_name)
            with Image.open(img_path) as img:
                img = img.convert('RGB')
                img = img.resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img) / 255.0
                images.append(img_array)
                labels.append(1)
                count += 1
                if count % 100 == 0:
                    print(f"  Loaded {count} images")
        except Exception as e:
            pass

print(f"  Total Fractured: {np.sum(np.array(labels) == 1)}")

print("Loading Non-fractured images...")
count = 0
for img_name in os.listdir(non_fractured_path):
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        try:
            img_path = os.path.join(non_fractured_path, img_name)
            with Image.open(img_path) as img:
                img = img.convert('RGB')
                img = img.resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img) / 255.0
                images.append(img_array)
                labels.append(0)
                count += 1
                if count % 500 == 0:
                    print(f"  Loaded {count} images")
        except Exception as e:
            pass

print(f"  Total Non-fractured: {np.sum(np.array(labels) == 0)}")

X = np.array(images)
y = np.array(labels)

print(f"\nTotal valid images: {len(X)}")
print(f"Data shape: {X.shape}")
print(f"Class distribution: {np.bincount(y)}")

if len(X) < 100:
    print("ERROR: Not enough valid images!")
    exit(1)

# Step 2: Create splits
print("\n2. SPLITTING DATA (70% Train, 10% Val, 20% Test)")

from sklearn.model_selection import train_test_split

indices = np.arange(len(X))
np.random.shuffle(indices)

train_idx = indices[:int(0.7*len(X))]
val_idx = indices[int(0.7*len(X)):int(0.8*len(X))]
test_idx = indices[int(0.8*len(X)):]

X_train = X[train_idx]
y_train = y[train_idx]
X_val = X[val_idx]
y_val = y[val_idx]
X_test = X[test_idx]
y_test = y[test_idx]

print(f"Train: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Val: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

print(f"Train classes: {np.bincount(y_train)}")
print(f"Val classes: {np.bincount(y_val)}")
print(f"Test classes: {np.bincount(y_test)}")

# Step 3: Data augmentation
print("\n3. SETTING UP DATA AUGMENTATION")

from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    fill_mode='nearest'
)

print("Data augmentation configured")

# Step 4: Build model
print("\n4. BUILDING NASNETMOBILE MODEL")

print("Loading pre-trained NasNetMobile...")
base_model = NASNetMobile(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    weights='imagenet',
    include_top=False
)
base_model.trainable = False
print("[OK] Base model loaded")

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.applications.nasnet.preprocess_input(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(1, activation='sigmoid')(x)

model = Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("[OK] Model compiled")

# Step 5: Training
print("\n5. TRAINING MODEL")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}\n")

# Create augmented training data
train_dataset = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE, shuffle=True)
val_dataset = [(X_val, y_val)]  # Single batch for validation

history = model.fit(
    train_dataset,
    steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[
        ModelCheckpoint('FracAtlas_NasNetMobile.h5', monitor='val_loss', save_best_only=True, verbose=0),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ],
    verbose=1
)

print("\n[OK] Training complete!")

# Step 6: Evaluate
print("\n6. EVALUATING ON TEST SET")

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = (y_pred_probs > 0.5).astype('int32').flatten()

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-fractured', 'Fractured'], digits=4))

accuracy = np.mean(y_test == y_pred)
print(f"\nTest Accuracy: {accuracy:.4f}")

fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)
print(f"ROC AUC Score: {roc_auc:.4f}")

# Step 7: Plots
print("\n7. GENERATING PLOTS")

# Confusion Matrix
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap='Blues', aspect='auto')
plt.colorbar()
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='black', fontsize=14, fontweight='bold')
plt.xticks([0, 1], ['Non-fractured', 'Fractured'])
plt.yticks([0, 1], ['Non-fractured', 'Fractured'])
plt.title('Confusion Matrix - NasNetMobile on FracAtlas')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("[OK] Confusion matrix saved")
plt.close()

# Training history
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[1].set_title('Model Loss', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('accuracy_loss_plots.png', dpi=300, bbox_inches='tight')
print("[OK] Accuracy and Loss plots saved")
plt.close()

# ROC Curve
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - NasNetMobile on FracAtlas')
plt.legend(loc="lower right", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
print("[OK] ROC curve saved")
plt.close()

# Step 8: Summary
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)

print(f"\nDataset Information:")
print(f"  Total valid images: {len(X)}")
print(f"  Training samples: {len(X_train)}")
print(f"  Validation samples: {len(X_val)}")
print(f"  Test samples: {len(X_test)}")

print(f"\nModel Configuration:")
print(f"  Model: NasNetMobile")
print(f"  Input Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Learning Rate: 1e-4")

print(f"\nTraining Results:")
print(f"  Epochs trained: {len(history.history['accuracy'])}")
print(f"  Final Train Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"  Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"  Final Train Loss: {history.history['loss'][-1]:.4f}")
print(f"  Final Val Loss: {history.history['val_loss'][-1]:.4f}")

print(f"\nTest Set Performance:")
print(f"  Test Accuracy: {accuracy:.4f}")
print(f"  ROC AUC Score: {roc_auc:.4f}")

tn, fp, fn, tp = cm.ravel()
print(f"\nConfusion Matrix Analysis:")
print(f"  True Negatives: {tn}")
print(f"  False Positives: {fp}")
print(f"  False Negatives: {fn}")
print(f"  True Positives: {tp}")
print(f"  Sensitivity (Recall): {tp/(tp+fn):.4f}")
print(f"  Specificity: {tn/(tn+fp):.4f}")
print(f"  Precision: {tp/(tp+fp):.4f}")
print(f"  F1-Score: {2*tp/(2*tp+fp+fn):.4f}")

if os.path.exists('FracAtlas_NasNetMobile.h5'):
    model_size = os.path.getsize('FracAtlas_NasNetMobile.h5') / (1024*1024)
    print(f"\n[OK] Model saved as: FracAtlas_NasNetMobile.h5 ({model_size:.1f} MB)")

print("="*70)
