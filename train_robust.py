"""
FracAtlas Binary Classification with NasNetMobile
Handles corrupted images gracefully
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from PIL import Image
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
print("FracAtlas Binary Classification with NasNetMobile")
print("="*70)

# Configuration
DATASET_ROOT = r'd:\LAB_TASK14\FracAtlas\images'
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25

# 1. VALIDATE AND COLLECT IMAGES
print("\n1. VALIDATING DATASET")
fractured_path = os.path.join(DATASET_ROOT, 'Fractured')
non_fractured_path = os.path.join(DATASET_ROOT, 'Non_fractured')

image_paths = []
labels = []
corrupted = 0

print("Scanning Fractured class...")
for img in os.listdir(fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(fractured_path, img)
        try:
            with Image.open(img_path) as im:
                im.verify()
            image_paths.append(img_path)
            labels.append(1)
        except:
            corrupted += 1

print(f"  Found: {len([l for l in labels if l == 1])} valid images")
print(f"  Corrupted: {corrupted}")

corrupted_non = 0
print("Scanning Non-fractured class...")
for img in os.listdir(non_fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(non_fractured_path, img)
        try:
            with Image.open(img_path) as im:
                im.verify()
            image_paths.append(img_path)
            labels.append(0)
        except:
            corrupted_non += 1

print(f"  Found: {len([l for l in labels if l == 0])} valid images")
print(f"  Corrupted: {corrupted_non}")

image_paths = np.array(image_paths)
labels = np.array(labels)

print(f"\nTotal valid images: {len(image_paths)}")
print(f"Class distribution: {np.bincount(labels)}")

if len(image_paths) < 100:
    print("ERROR: Not enough valid images!")
    exit(1)

# 2. SPLIT DATA
print("\n2. SPLITTING DATASET (70% Train, 10% Val, 20% Test)")

X_trainval, X_test, y_trainval, y_test = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1/0.7, random_state=42, stratify=y_trainval
)

print(f"Train: {len(X_train)} ({len(X_train)/len(image_paths)*100:.1f}%)")
print(f"Val: {len(X_val)} ({len(X_val)/len(image_paths)*100:.1f}%)")
print(f"Test: {len(X_test)} ({len(X_test)/len(image_paths)*100:.1f}%)")

# 3. CUSTOM DATA GENERATOR
print("\n3. CREATING CUSTOM DATA GENERATOR")

def create_generator(image_paths, labels, img_size, batch_size, augment=False):
    """Create data generator that skips corrupted images"""
    def generator():
        indices = np.arange(len(image_paths))
        if augment:
            np.random.shuffle(indices)
        
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_images = []
            batch_labels = []
            
            for idx in batch_indices:
                try:
                    img = keras.preprocessing.image.load_img(
                        image_paths[idx], target_size=(img_size, img_size)
                    )
                    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
                    batch_images.append(img_array)
                    batch_labels.append(labels[idx])
                except:
                    continue
            
            if len(batch_images) > 0:
                yield np.array(batch_images), np.array(batch_labels)
    
    return generator()

# Create generators
train_gen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1
)

# Create dataset from generator
train_dataset = tf.data.Dataset.from_generator(
    lambda: create_generator(X_train, y_train, IMG_SIZE, BATCH_SIZE, augment=True),
    output_signature=(
        tf.TensorSpec(shape=(None, IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.int32)
    )
).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_generator(
    lambda: create_generator(X_val, y_val, IMG_SIZE, BATCH_SIZE, augment=False),
    output_signature=(
        tf.TensorSpec(shape=(None, IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.int32)
    )
).prefetch(tf.data.AUTOTUNE)

# 4. BUILD MODEL
print("\n4. BUILDING NASNETMOBILE MODEL")

print("Loading pre-trained NasNetMobile...")
base_model = NASNetMobile(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    weights='imagenet',
    include_top=False
)
base_model.trainable = False
print("[OK] Base model loaded")

print("Building custom layers...")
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

# 5. TRAIN
print("\n5. TRAINING MODEL")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")

history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset,
    callbacks=[
        ModelCheckpoint('FracAtlas_NasNetMobile.h5', monitor='val_loss', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    ],
    verbose=1
)

print("\n[OK] Training complete!")

# 6. EVALUATE
print("\n6. EVALUATING ON TEST SET")

# Load test images
test_images = []
test_labels_clean = []
for path, label in zip(X_test, y_test):
    try:
        img = keras.preprocessing.image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = keras.preprocessing.image.img_to_array(img) / 255.0
        test_images.append(img_array)
        test_labels_clean.append(label)
    except:
        continue

X_test_data = np.array(test_images)
y_test_clean = np.array(test_labels_clean)

print(f"Loaded {len(X_test_data)} valid test images")

# Predictions
y_pred_probs = model.predict(X_test_data, verbose=0)
y_pred = (y_pred_probs > 0.5).astype('int32').flatten()

# Metrics
cm = confusion_matrix(y_test_clean, y_pred)
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test_clean, y_pred, target_names=['Non-fractured', 'Fractured'], digits=4))

accuracy = np.mean(y_test_clean == y_pred)
print(f"\nTest Accuracy: {accuracy:.4f}")

fpr, tpr, _ = roc_curve(y_test_clean, y_pred_probs)
roc_auc = auc(fpr, tpr)
print(f"ROC AUC Score: {roc_auc:.4f}")

# 7. PLOTS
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

# 8. SUMMARY
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"\nDataset Information:")
print(f"  Valid images: {len(image_paths)}")
print(f"  Corrupted images: {corrupted + corrupted_non}")
print(f"  Training samples: {len(X_train)}")
print(f"  Validation samples: {len(X_val)}")
print(f"  Test samples: {len(X_test)}")

print(f"\nModel Configuration:")
print(f"  Model: NasNetMobile")
print(f"  Input Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  Epochs Trained: {len(history.history['accuracy'])}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Learning Rate: 1e-4")

print(f"\nTraining Results:")
if len(history.history['accuracy']) > 0:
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
if (tp + fn) > 0:
    print(f"  Sensitivity (Recall): {tp/(tp+fn):.4f}")
if (tn + fp) > 0:
    print(f"  Specificity: {tn/(tn+fp):.4f}")
if (tp + fp) > 0:
    print(f"  Precision: {tp/(tp+fp):.4f}")
if (2*tp + fp + fn) > 0:
    print(f"  F1-Score: {2*tp/(2*tp+fp+fn):.4f}")

print(f"\n[OK] Model saved as: FracAtlas_NasNetMobile.h5")
print("="*70)
