import os
import sys
from PIL import Image

# Directories to scan
base_dir = os.path.abspath(os.path.join('d:/LAB_TASK14', 'FracAtlas'))
split_dirs = ['train', 'validation', 'test']
corrupted_files = []

for split in split_dirs:
    split_path = os.path.join(base_dir, split)
    for class_name in ['Fractured', 'Non_fractured']:
        class_path = os.path.join(split_path, class_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            fpath = os.path.join(class_path, fname)
            try:
                with Image.open(fpath) as img:
                    img.verify()  # verify integrity
            except Exception as e:
                corrupted_files.append(fpath)
                print(f"Corrupted image detected: {fpath} ({e})")

if corrupted_files:
    print(f"Found {len(corrupted_files)} corrupted images. Removing them...")
    for fpath in corrupted_files:
        try:
            os.remove(fpath)
            print(f"Removed {fpath}")
        except Exception as e:
            print(f"Failed to remove {fpath}: {e}")
else:
    print("No corrupted images found.")
