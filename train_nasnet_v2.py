"""
FracAtlas Binary Classification with NasNetMobile
Transfer Learning approach for bone fracture detection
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
print("FracAtlas Binary Classification with NasNetMobile")
print("="*70)
print(f"TensorFlow version: {tf.__version__}")
print(f"Python version: {sys.version}")

# ==================== CONFIGURATION ====================
DATASET_ROOT = r'd:\LAB_TASK14\FracAtlas\images'
FRACTURED_PATH = os.path.join(DATASET_ROOT, 'Fractured')
NON_FRACTURED_PATH = os.path.join(DATASET_ROOT, 'Non_fractured')
IMG_SIZE = 224
BATCH_SIZE = 16  # Reduced for memory efficiency
EPOCHS = 25
LEARNING_RATE = 1e-4

print("\n" + "="*70)
print("1. CHECKING DATASET")
print("="*70)

fractured_count = len([f for f in os.listdir(FRACTURED_PATH) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
non_fractured_count = len([f for f in os.listdir(NON_FRACTURED_PATH) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

print(f"Fractured images: {fractured_count}")
print(f"Non-fractured images: {non_fractured_count}")
print(f"Total images: {fractured_count + non_fractured_count}")

# ==================== COLLECT IMAGE PATHS ====================
print("\n" + "="*70)
print("2. COLLECTING IMAGE PATHS")
print("="*70)

image_paths = []
labels = []

for img in os.listdir(FRACTURED_PATH):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(FRACTURED_PATH, img))
        labels.append(1)

for img in os.listdir(NON_FRACTURED_PATH):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        image_paths.append(os.path.join(NON_FRACTURED_PATH, img))
        labels.append(0)

image_paths = np.array(image_paths)
labels = np.array(labels)

print(f"Total paths collected: {len(image_paths)}")
print(f"Class distribution: Fractured={np.sum(labels)}, Non-fractured={len(labels)-np.sum(labels)}")

# ==================== SPLIT DATASET ====================
print("\n" + "="*70)
print("3. SPLITTING DATASET (70% Train, 10% Val, 20% Test)")
print("="*70)

X_trainval, X_test, y_trainval, y_test = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1/0.7, random_state=42, stratify=y_trainval
)

print(f"Train: {len(X_train)} ({len(X_train)/len(image_paths)*100:.1f}%)")
print(f"Val: {len(X_val)} ({len(X_val)/len(image_paths)*100:.1f}%)")
print(f"Test: {len(X_test)} ({len(X_test)/len(image_paths)*100:.1f}%)")

# ==================== CREATE DATA GENERATORS ====================
print("\n" + "="*70)
print("4. CREATING DATA GENERATORS")
print("="*70)

train_generator = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    fill_mode='nearest'
)

val_generator = ImageDataGenerator(rescale=1./255)
test_generator = ImageDataGenerator(rescale=1./255)

def create_data_generator_from_paths(image_paths, labels, generator, img_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True):
    """Create a generator from image paths"""
    def data_gen():
        indices = np.arange(len(image_paths))
        if shuffle:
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
                    img_array = keras.preprocessing.image.img_to_array(img)
                    batch_images.append(img_array)
                    batch_labels.append(labels[idx])
                except Exception as e:
                    print(f"Warning: Could not load {image_paths[idx]}")
                    continue
            
            if len(batch_images) > 0:
                batch_images = np.array(batch_images)
                batch_labels = np.array(batch_labels)
                batch_images = generator.flow(batch_images, batch_size=len(batch_images), shuffle=False).next()
                yield batch_images, batch_labels
    
    return data_gen()

# ==================== BUILD MODEL ====================
print("\n" + "="*70)
print("5. BUILDING NASNETMOBILE MODEL")
print("="*70)

print("Loading pre-trained NasNetMobile (this may take 2-3 minutes)...")
base_model = NASNetMobile(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    weights='imagenet',
    include_top=False
)
base_model.trainable = False
print("✓ Base model loaded")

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

optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("✓ Model compiled")

print("\nModel Architecture:")
model.summary()

# ==================== SETUP CALLBACKS ====================
print("\n" + "="*70)
print("6. SETTING UP CALLBACKS")
print("="*70)

checkpoint = ModelCheckpoint(
    'FracAtlas_NasNetMobile.h5',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

print("✓ Callbacks configured")

# ==================== TRAINING ====================
print("\n" + "="*70)
print("7. TRAINING MODEL")
print("="*70)
print(f"Training for {EPOCHS} epochs with batch size {BATCH_SIZE}")

train_data = create_data_generator_from_paths(X_train, y_train, train_generator, batch_size=BATCH_SIZE)
val_data = create_data_generator_from_paths(X_val, y_val, val_generator, batch_size=BATCH_SIZE, shuffle=False)

steps_per_epoch = max(1, len(X_train) // BATCH_SIZE)
validation_steps = max(1, len(X_val) // BATCH_SIZE)

print(f"Steps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

history = model.fit(
    train_data,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=val_data,
    validation_steps=validation_steps,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

print("\n✓ Training completed!")

# ==================== EVALUATION ====================
print("\n" + "="*70)
print("8. EVALUATING MODEL")
print("="*70)

print("Loading test data and making predictions...")
test_images = []
for i, path in enumerate(X_test):
    try:
        img = keras.preprocessing.image.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = keras.preprocessing.image.img_to_array(img)
        img_array = img_array / 255.0
        test_images.append(img_array)
    except:
        pass

X_test_data = np.array(test_images)
print(f"Loaded {len(X_test_data)} test images")

y_pred_probs = model.predict(X_test_data, verbose=0)
y_pred = (y_pred_probs > 0.5).astype('int32').flatten()

# Trim y_test to match predictions
y_test = y_test[:len(y_pred)]

# ==================== METRICS ====================
print("\n" + "="*70)
print("9. PERFORMANCE METRICS")
print("="*70)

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

# ==================== PLOTTING ====================
print("\n" + "="*70)
print("10. GENERATING PLOTS")
print("="*70)

# Plot 1: Confusion Matrix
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
print("✓ Confusion matrix saved")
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
print("✓ Accuracy and Loss plots saved")
plt.close()

# Plot 3: ROC Curve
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
print("✓ ROC curve saved")
plt.close()

# ==================== FINAL SUMMARY ====================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"\nDataset Information:")
print(f"  Total samples: {len(image_paths)}")
print(f"  Training samples: {len(X_train)}")
print(f"  Validation samples: {len(X_val)}")
print(f"  Test samples: {len(X_test)}")

print(f"\nModel Configuration:")
print(f"  Model: NasNetMobile")
print(f"  Input Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  Epochs: {EPOCHS}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Learning Rate: {LEARNING_RATE}")

print(f"\nTraining Results:")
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

print(f"\n✓ Model saved as: FracAtlas_NasNetMobile.h5")
print("="*70)
