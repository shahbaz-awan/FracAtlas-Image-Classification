import os
import shutil
from sklearn.model_selection import train_test_split

BASE_DIR = './FracAtlas'
SOURCE_DIR = os.path.join(BASE_DIR, 'Images')
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VALID_DIR = os.path.join(BASE_DIR, 'validation')
TEST_DIR = os.path.join(BASE_DIR, 'test')

# Ensure target directories exist
for d in [TRAIN_DIR, VALID_DIR, TEST_DIR]:
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(d, 'Fractured'), exist_ok=True)
    os.makedirs(os.path.join(d, 'Non_fractured'), exist_ok=True)

# Gather filepaths and labels
all_filepaths = []
all_labels = []
for class_name in ['Fractured', 'Non_fractured']:
    class_path = os.path.join(SOURCE_DIR, class_name)
    files = [os.path.join(class_path, f) for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    all_filepaths.extend(files)
    all_labels.extend([class_name] * len(files))

# Split
train_val_files, test_files, train_val_labels, test_labels = train_test_split(
    all_filepaths, all_labels, test_size=0.20, stratify=all_labels, random_state=42)
train_files, val_files, train_labels, val_labels = train_test_split(
    train_val_files, train_val_labels, test_size=(1/8), stratify=train_val_labels, random_state=42)

def copy_files(file_list, target_dir):
    for fp in file_list:
        class_name = os.path.basename(os.path.dirname(fp))
        dest = os.path.join(target_dir, class_name, os.path.basename(fp))
        shutil.copy(fp, dest)

copy_files(train_files, TRAIN_DIR)
copy_files(val_files, VALID_DIR)
copy_files(test_files, TEST_DIR)

print('Data split and copied successfully.')
