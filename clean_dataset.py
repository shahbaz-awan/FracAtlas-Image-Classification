"""
Clean corrupted images from FracAtlas dataset
"""
import os
from PIL import Image

print("="*70)
print("Cleaning FracAtlas Dataset - Removing Corrupted Images")
print("="*70)

DATASET_ROOT = r'd:\LAB_TASK14\FracAtlas\images'
fractured_path = os.path.join(DATASET_ROOT, 'Fractured')
non_fractured_path = os.path.join(DATASET_ROOT, 'Non_fractured')

# Clean Fractured
print("\nScanning Fractured class...")
corrupted_count = 0
valid_count = 0

for img in os.listdir(fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(fractured_path, img)
        try:
            with Image.open(img_path) as im:
                im.verify()
            valid_count += 1
        except Exception as e:
            try:
                os.remove(img_path)
                print(f"  Removed corrupted: {img}")
                corrupted_count += 1
            except:
                pass

print(f"Fractured: {valid_count} valid, {corrupted_count} removed")

# Clean Non-fractured
print("\nScanning Non-fractured class...")
corrupted_count = 0
valid_count = 0

for img in os.listdir(non_fractured_path):
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(non_fractured_path, img)
        try:
            with Image.open(img_path) as im:
                im.verify()
            valid_count += 1
        except Exception as e:
            try:
                os.remove(img_path)
                print(f"  Removed corrupted: {img}")
                corrupted_count += 1
            except:
                pass

print(f"Non-fractured: {valid_count} valid, {corrupted_count} removed")

# Count remaining
fractured_final = len([f for f in os.listdir(fractured_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
non_fractured_final = len([f for f in os.listdir(non_fractured_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

print(f"\n" + "="*70)
print(f"FINAL DATASET STATE")
print(f"  Fractured: {fractured_final} images")
print(f"  Non-fractured: {non_fractured_final} images")
print(f"  Total: {fractured_final + non_fractured_final} images")
print("="*70)
