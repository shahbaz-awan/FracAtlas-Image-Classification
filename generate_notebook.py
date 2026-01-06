import nbformat

nb = nbformat.v4.new_notebook()

# Cell 1: imports
cell1 = nbformat.v4.new_code_cell(source='''import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import NASNetMobile
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns''')
nb.cells.append(cell1)

# Cell 2: global constants
cell2 = nbformat.v4.new_code_cell(source='''# --- Global Constants (As per Lab Requirements) ---
MODEL_NAME = 'NASNetMobile'
DATASET_NAME = 'FracAtlas'
IMAGE_SIZE = (224, 224) # Use 224x224 for NASNetMobile
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4 # 0.0001
PATIENCE = 5
RANDOM_SEED = 42 # For reproducibility''')
nb.cells.append(cell2)

# Cell 3: define directories
cell3 = nbformat.v4.new_code_cell(source='''# --- Define Directory Paths ---
BASE_DIR = './FracAtlas' # Set this to your dataset location
SOURCE_DIR = os.path.join(BASE_DIR, 'Images') # Directory containing 'Fractured' and 'Non_fractured' sub-folders

TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VALID_DIR = os.path.join(BASE_DIR, 'validation')
TEST_DIR = os.path.join(BASE_DIR, 'test')

# Ensure target directories exist and are clean (Use this with caution!)
for d in [TRAIN_DIR, VALID_DIR, TEST_DIR]:
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    os.makedirs(os.path.join(d, 'Fractured'))
    os.makedirs(os.path.join(d, 'Non_fractured'))
''')
nb.cells.append(cell3)

# Cell 4: gather and split data
cell4 = nbformat.v4.new_code_cell(source='''# --- Image Gathering and Splitting Logic ---
# This simulates the file-level 70/10/20 split
all_filepaths = []
all_labels = []

# Collect all file paths and labels
for class_name in ['Fractured', 'Non_fractured']:
    class_path = os.path.join(SOURCE_DIR, class_name)
    files = [os.path.join(class_path, f) for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    all_filepaths.extend(files)
    all_labels.extend([class_name] * len(files))

# Initial split: 80% (Train+Validation) vs 20% (Test)
train_val_files, test_files, train_val_labels, test_labels = train_test_split(
    all_filepaths, all_labels, test_size=0.20, stratify=all_labels, random_state=RANDOM_SEED)

# Second split: Train vs Validation (70% vs 10% of total, which is 7/8 of train_val set)
train_files, val_files, train_labels, val_labels = train_test_split(
    train_val_files, train_val_labels, test_size=(1/8), stratify=train_val_labels, random_state=RANDOM_SEED)

print(f"Total Images: {len(all_filepaths)}")
print(f"Training Images: {len(train_files)} (approx 70%)")
print(f"Validation Images: {len(val_files)} (approx 10%)")
print(f"Testing Images: {len(test_files)} (approx 20%)")
''')
nb.cells.append(cell4)

# Cell 5: (optional) move files – commented out
cell5 = nbformat.v4.new_code_cell(source='''# --- Move files to the new split directories (Manual/Programmatic Split) ---
def move_files(file_list, target_dir):
    for filepath in file_list:
        class_name = os.path.basename(os.path.dirname(filepath))
        dest_path = os.path.join(target_dir, class_name, os.path.basename(filepath))
        shutil.copy(filepath, dest_path)

# Uncomment to actually copy files
# move_files(train_files, TRAIN_DIR)
# move_files(val_files, VALID_DIR)
# move_files(test_files, TEST_DIR)
''')
nb.cells.append(cell5)

# Cell 6: data generators
cell6 = nbformat.v4.new_code_cell(source='''# Data generators
from tensorflow.keras.applications.nasnet import preprocess_input as nasnet_preprocess_input

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest')

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True,
    seed=RANDOM_SEED)

validation_generator = val_test_datagen.flow_from_directory(
    VALID_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False)

test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False)
''')
nb.cells.append(cell6)

# Cell 7: model definition
cell7 = nbformat.v4.new_code_cell(source='''# Model definition
base_model = NASNetMobile(weights='imagenet', include_top=False, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
base_model.trainable = False

x = base_model.output
x = tf.keras.layers.Lambda(nasnet_preprocess_input, input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))(x)

x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=x)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()
''')
nb.cells.append(cell7)

# Cell 8: callbacks and training
cell8 = nbformat.v4.new_code_cell(source='''# Callbacks and training
checkpoint_filepath = f"{DATASET_NAME}_{MODEL_NAME}.h5"
checkpoint_cb = ModelCheckpoint(filepath=checkpoint_filepath, save_best_only=True, monitor='val_accuracy', mode='max', verbose=1)
early_stopping_cb = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1)

history = model.fit(train_generator, epochs=EPOCHS, validation_data=validation_generator, callbacks=[checkpoint_cb, early_stopping_cb])
''')
nb.cells.append(cell8)

# Cell 9: evaluation and reporting (optional)
cell9 = nbformat.v4.new_code_cell(source='''# Evaluation
try:
    model.load_weights(checkpoint_filepath)
    print(f"Loaded best model weights from {checkpoint_filepath}")
except:
    print("Could not load saved weights. Using final epoch weights.")

loss, accuracy = model.evaluate(test_generator, steps=len(test_generator), verbose=1)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")
''')
nb.cells.append(cell9)

# Write notebook to file
with open('CV_LABTASK_14_fixed.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
