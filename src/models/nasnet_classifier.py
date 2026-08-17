"""
Model architecture: frozen NASNetMobile backbone + a small classification head.

This is the architecture every training script variant in this repo's history
converged on (see ../../archive/ for the ~11 prior attempts) - extracted once
here instead of copy-pasted per script.
"""
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import NASNetMobile
from tensorflow.keras.applications.nasnet import preprocess_input


def build_model(img_size: int = 224, dropout1: float = 0.5, dropout2: float = 0.3) -> keras.Model:
    """Build a binary fracture classifier on top of frozen ImageNet NASNetMobile features."""
    base_model = NASNetMobile(
        input_shape=(img_size, img_size, 3),
        weights="imagenet",
        include_top=False,
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout1)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="fracatlas_nasnet_classifier")
