import tensorflow as tf
import numpy as np
import os
from pathlib import Path

print("TensorFlow version:", tf.__version__)

# Set up paths
base_path = Path(r"d:\LAB_TASK14\FracAtlas\images")
fractured_path = base_path / "Fractured"
non_fractured_path = base_path / "Non_fractured"

# Get image paths
fractured_images = list(fractured_path.glob("*.jpg"))
non_fractured_images = list(non_fractured_path.glob("*.jpg"))

print(f"Fractured: {len(fractured_images)}, Non-fractured: {len(non_fractured_images)}")

# Create small test dataset
test_images = fractured_images[:5] + non_fractured_images[:5]
test_labels = [1]*5 + [0]*5

print(f"\nTest batch size: {len(test_images)}")

# Test loading function
def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (224, 224))
    img = img / 255.0
    return img, label

# Create dataset
dataset = tf.data.Dataset.from_tensor_slices((
    [str(p) for p in test_images],
    test_labels
))

print("\nTesting image loading...")
dataset = dataset.map(load_image, num_parallel_calls=4)
dataset = dataset.batch(2)

count = 0
for batch_images, batch_labels in dataset:
    count += 1
    print(f"Batch {count}: images shape {batch_images.shape}, labels {batch_labels.numpy()}")

print("\nPipeline test completed successfully!")
