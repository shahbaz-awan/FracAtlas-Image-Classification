import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except ImportError:
    print("Warning: seaborn not available, using matplotlib only")
    sns = None
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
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

print(f"TensorFlow version: {tf.__version__}")
print("="*60)

# ==================== CONFIGURATION ====================
dataset_root = r'd:\LAB_TASK14\FracAtlas\images'
fractured_path = os.path.join(dataset_root, 'Fractured')
non_fractured_path = os.path.join(dataset_root, 'Non_fractured')

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4

print("\n1. CHECKING DATASET")
print(f"Fractured folder exists: {os.path.exists(fractured_path)}")
print(f"Non-fractured folder exists: {os.path.exists(non_fractured_path)}")

fractured_count = len(os.listdir(fractured_path)) if os.path.exists(fractured_path) else 0
non_fractured_count = len(os.listdir(non_fractured_path)) if os.path.exists(non_fractured_path) else 0

print(f"\nDataset Statistics:")
print(f"  Fractured images: {fractured_count}")
print(f"  Non-fractured images: {non_fractured_count}")
print(f"  Total images: {fractured_count + non_fractured_count}")

# ==================== LOAD DATA ====================
print("\n2. LOADING DATASET")
image_paths = []
labels = []

# Load fractured images (label=1)
for img in os.listdir(fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(fractured_path, img))
        labels.append(1)

# Load non-fractured images (label=0)
for img in os.listdir(non_fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(non_fractured_path, img))
        labels.append(0)

image_paths = np.array(image_paths)
labels = np.array(labels)

print(f"Total samples: {len(image_paths)}")
print(f"Class distribution: {np.bincount(labels)}")

# ==================== SPLIT DATASET ====================
print("\n3. SPLITTING DATASET (70% Train, 10% Val, 20% Test)")

# First split: 70% train+val, 20% test
X_trainval, X_test, y_trainval, y_test = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

# Second split: From 70%, split into 70% train and 30% val
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1/0.7, random_state=42, stratify=y_trainval
)

print(f"Train set: {len(X_train)} images ({len(X_train)/len(image_paths)*100:.1f}%)")
print(f"Validation set: {len(X_val)} images ({len(X_val)/len(image_paths)*100:.1f}%)")
print(f"Test set: {len(X_test)} images ({len(X_test)/len(image_paths)*100:.1f}%)")

print(f"\nTrain class distribution: {np.bincount(y_train)}")
print(f"Val class distribution: {np.bincount(y_val)}")
print(f"Test class distribution: {np.bincount(y_test)}")

# ==================== LOAD IMAGES ====================
print("\n4. LOADING IMAGES INTO MEMORY")

def load_and_preprocess_image(img_path, img_size=IMG_SIZE):
    """Load image and convert to array"""
    try:
        img = keras.preprocessing.image.load_img(img_path, target_size=(img_size, img_size))
        img_array = keras.preprocessing.image.img_to_array(img)
        return img_array
    except Exception as e:
        print(f"  Warning: Could not load {img_path}: {str(e)}")
        return None

print("Loading training images...")
X_train_list = []
for i, path in enumerate(X_train):
    img = load_and_preprocess_image(path)
    if img is not None:
        X_train_list.append(img)
    if (i + 1) % 10 == 0:
        print(f"  Loaded {i + 1}/{len(X_train)} training images")
X_train_data = np.array(X_train_list)

print("Loading validation images...")
X_val_list = []
for i, path in enumerate(X_val):
    img = load_and_preprocess_image(path)
    if img is not None:
        X_val_list.append(img)
    if (i + 1) % 5 == 0:
        print(f"  Loaded {i + 1}/{len(X_val)} validation images")
X_val_data = np.array(X_val_list)

print("Loading test images...")
X_test_list = []
for i, path in enumerate(X_test):
    img = load_and_preprocess_image(path)
    if img is not None:
        X_test_list.append(img)
    if (i + 1) % 5 == 0:
        print(f"  Loaded {i + 1}/{len(X_test)} test images")
X_test_data = np.array(X_test_list)

print(f"\nTrain data shape: {X_train_data.shape}")
print(f"Val data shape: {X_val_data.shape}")
print(f"Test data shape: {X_test_data.shape}")

# ==================== CREATE MODEL ====================
print("\n5. CREATING NASNETMOBILE MODEL")
print("Loading pre-trained NasNetMobile...")
print("(This may take a few minutes on first load...)")

try:
    base_model = NASNetMobile(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        weights='imagenet',
        include_top=False
    )
except Exception as e:
    print(f"Error loading NasNetMobile: {e}")
    print("Retrying with different approach...")
    base_model = NASNetMobile(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        weights='imagenet',
        include_top=False
    )

# Freeze base model weights
base_model.trainable = False
print("Base model loaded and frozen.")

# Build custom top layers
inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# Preprocess input using NasNetMobile preprocessing
x = tf.keras.applications.nasnet.preprocess_input(inputs)

# Pass through base model
x = base_model(x, training=False)

# Add custom top layers
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(1, activation='sigmoid')(x)

# Create model
model = Model(inputs=inputs, outputs=outputs)

# Compile model
optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# ==================== DATA AUGMENTATION ====================
print("\n6. SETTING UP DATA AUGMENTATION")

# Training data augmentation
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

# Validation and test data - only rescale
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

print("Data augmentation pipeline configured.")

# ==================== CALLBACKS ====================
print("\n7. CONFIGURING CALLBACKS")

checkpoint_callback = ModelCheckpoint(
    'FracAtlas_NasNetMobile.h5',
    monitor='val_loss',
    save_best_only=True,
    mode='min',
    verbose=1
)

early_stopping_callback = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

callbacks = [checkpoint_callback, early_stopping_callback]
print("Callbacks configured.")

# ==================== TRAINING ====================
print("\n8. TRAINING MODEL")
print(f"Training for {EPOCHS} epochs...")

# Apply augmentation to training data
X_train_augmented = train_datagen.flow(X_train_data, y_train, batch_size=BATCH_SIZE, shuffle=True)
X_val_processed = val_datagen.flow(X_val_data, y_val, batch_size=BATCH_SIZE, shuffle=False)

steps_per_epoch = len(X_train_data) // BATCH_SIZE
validation_steps = len(X_val_data) // BATCH_SIZE

print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

history = model.fit(
    X_train_augmented,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=X_val_processed,
    validation_steps=validation_steps,
    callbacks=callbacks,
    verbose=1
)

print("\nTraining completed!")

# ==================== PREDICTIONS ====================
print("\n9. MAKING PREDICTIONS ON TEST SET")

X_test_processed = test_datagen.flow(X_test_data, batch_size=BATCH_SIZE, shuffle=False)
y_pred_probs = model.predict(X_test_processed, verbose=0)
y_pred = (y_pred_probs > 0.5).astype('int32').flatten()

print(f"Predictions shape: {y_pred.shape}")
print(f"Unique predictions: {np.unique(y_pred)}")

# ==================== EVALUATION ====================
print("\n10. EVALUATION METRICS")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Classification Report
class_report = classification_report(
    y_test, y_pred, 
    target_names=['Non-fractured', 'Fractured'],
    digits=4
)

print("\nClassification Report:")
print(class_report)

# Accuracy
accuracy = np.mean(y_test == y_pred)
print(f"\nTest Accuracy: {accuracy:.4f}")

# ROC AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)
print(f"ROC AUC Score: {roc_auc:.4f}")

# ==================== PLOTTING ====================
print("\n11. GENERATING PLOTS")

# Plot 1: Confusion Matrix
fig = plt.figure(figsize=(10, 8))
if sns:
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Non-fractured', 'Fractured'],
                yticklabels=['Non-fractured', 'Fractured'])
else:
    # Fallback matplotlib plot
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='black', fontsize=14)
    plt.xticks([0, 1], ['Non-fractured', 'Fractured'])
    plt.yticks([0, 1], ['Non-fractured', 'Fractured'])
plt.title('Confusion Matrix - NasNetMobile on FracAtlas')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Confusion matrix plot saved.")
plt.close()

# Plot 2: Accuracy and Loss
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
print("Accuracy and Loss plots saved.")
plt.close()

# Plot 3: ROC Curve
fig = plt.figure(figsize=(10, 8))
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
print("ROC curve plot saved.")
plt.close()

# ==================== SUMMARY ====================
print("\n" + "="*60)
print("FINAL SUMMARY - FracAtlas Binary Classification with NasNetMobile")
print("="*60)
print(f"\nDataset Information:")
print(f"  Total samples: {len(image_paths)}")
print(f"  Training samples: {len(X_train_data)}")
print(f"  Validation samples: {len(X_val_data)}")
print(f"  Test samples: {len(X_test_data)}")

print(f"\nModel Configuration:")
print(f"  Model: NasNetMobile")
print(f"  Input Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Learning Rate: {LEARNING_RATE}")
print(f"  Loss Function: Binary Crossentropy")
print(f"  Optimizer: Adam")

print(f"\nTraining Results:")
print(f"  Final Train Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"  Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"  Final Train Loss: {history.history['loss'][-1]:.4f}")
print(f"  Final Val Loss: {history.history['val_loss'][-1]:.4f}")

print(f"\nTest Set Performance:")
print(f"  Test Accuracy: {accuracy:.4f}")
print(f"  ROC AUC Score: {roc_auc:.4f}")

print(f"\nConfusion Matrix Analysis:")
tn, fp, fn, tp = cm.ravel()
print(f"  True Negatives: {tn}")
print(f"  False Positives: {fp}")
print(f"  False Negatives: {fn}")
print(f"  True Positives: {tp}")
print(f"  Sensitivity (Recall): {tp/(tp+fn):.4f}")
print(f"  Specificity: {tn/(tn+fp):.4f}")
print(f"  Precision: {tp/(tp+fp):.4f}")
print(f"  F1-Score: {2*tp/(2*tp+fp+fn):.4f}")

print(f"\nModel saved as: FracAtlas_NasNetMobile.h5")
print("="*60)
