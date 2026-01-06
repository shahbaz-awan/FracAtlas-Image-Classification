"""
FracAtlas Binary Classification with NasNetMobile
Final Version - With proper error handling
"""
import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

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

print(f"TensorFlow version: {tf.__version__}")
print(f"Dataset path: {DATASET_ROOT}")

# 1. Data generators
print("\n1. CREATING DATA GENERATORS")

# Training data generator with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    validation_split=0.3
)

try:
    print("Loading training data...")
    train_generator = train_datagen.flow_from_directory(
        DATASET_ROOT,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='training',
        classes={'Non_fractured': 0, 'Fractured': 1}
    )
    
    print("Loading validation data...")
    validation_generator = train_datagen.flow_from_directory(
        DATASET_ROOT,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        subset='validation',
        classes={'Non_fractured': 0, 'Fractured': 1}
    )
    
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {validation_generator.samples}")
    
except Exception as e:
    print(f"Error loading data: {e}")
    sys.exit(1)

# 2. Build model
print("\n2. BUILDING NASNETMOBILE MODEL")

try:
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
    print("\nModel Summary:")
    model.summary()

except Exception as e:
    print(f"Error building model: {e}")
    sys.exit(1)

# 3. Train
print("\n3. TRAINING MODEL")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
print("Training started...\n")

try:
    history = model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=max(1, validation_generator.samples // BATCH_SIZE),
        callbacks=[
            ModelCheckpoint(
                'FracAtlas_NasNetMobile.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            )
        ],
        verbose=1
    )
    
    print("\n[OK] Training complete!")

except Exception as e:
    print(f"Error during training: {e}")
    # Still save the model if training started
    try:
        model.save('FracAtlas_NasNetMobile.h5')
        print("[OK] Model saved despite error")
    except:
        pass

# 4. Plots
print("\n4. GENERATING PLOTS")

try:
    # Accuracy and Loss plots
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

except Exception as e:
    print(f"Error generating plots: {e}")

# 5. Summary
print("\n" + "="*70)
print("TRAINING SUMMARY")
print("="*70)

print(f"\nDataset Information:")
print(f"  Training samples: {train_generator.samples}")
print(f"  Validation samples: {validation_generator.samples}")
print(f"  Total: {train_generator.samples + validation_generator.samples}")

print(f"\nModel Configuration:")
print(f"  Model: NasNetMobile")
print(f"  Input Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Learning Rate: 1e-4")
print(f"  Data Augmentation: Yes")
print(f"    - Rotation: 10 degrees")
print(f"    - Shift: 10%")
print(f"    - Horizontal flip: Yes")
print(f"    - Zoom: 15%")
print(f"    - Shear: 10%")

if 'history' in locals():
    print(f"\nTraining Results:")
    print(f"  Epochs trained: {len(history.history['accuracy'])}")
    print(f"  Final Train Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"  Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"  Final Train Loss: {history.history['loss'][-1]:.4f}")
    print(f"  Final Val Loss: {history.history['val_loss'][-1]:.4f}")

# Check if model file exists
if os.path.exists('FracAtlas_NasNetMobile.h5'):
    model_size = os.path.getsize('FracAtlas_NasNetMobile.h5') / (1024*1024)
    print(f"\n[OK] Model saved as: FracAtlas_NasNetMobile.h5 ({model_size:.1f} MB)")
else:
    print("\n[WARNING] Model file not found")

print("="*70)
