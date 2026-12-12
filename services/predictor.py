"""Leaf disease classifier (EfficientNetB0 transfer-learning model, 7 classes).

The .h5 file was saved with Keras 3.5 and does not load with load_model() in newer
Keras versions, so the architecture is rebuilt here and only the weights are loaded.
"""
from __future__ import annotations

import logging
import os

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("PLANT_MODEL_PATH", r"D:\Ai\cap\cap\model\saved_model.h5")
IMG_SIZE = 224

# Keras' image_dataset_from_directory orders classes alphabetically by folder name.
CLASSES = sorted([
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
])

_model = None
_load_error: str | None = None


def _build():
    import keras

    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    base = keras.applications.EfficientNetB0(include_top=False, weights=None,
                                             input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inp)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.5)(x)
    out = keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    model = keras.Model(inp, out)
    model.load_weights(MODEL_PATH)
    return model


def get_model():
    global _model, _load_error
    if _model is None and _load_error is None:
        try:
            _model = _build()
            log.info("Loaded model from %s", MODEL_PATH)
        except Exception as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            log.error("Could not load model from %s: %s", MODEL_PATH, _load_error)
    return _model


def model_status() -> str | None:
    """None when the model is ready, otherwise a reason it is not."""
    get_model()
    return _load_error


def predict(image_path: str) -> list[tuple[str, float]]:
    """Return (class_id, probability) pairs, most likely first."""
    model = get_model()
    if model is None:
        raise RuntimeError(f"The disease model is not available ({_load_error}). "
                           f"Set PLANT_MODEL_PATH to the saved_model.h5 file.")
    img = Image.open(image_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    # The model was trained on RGB pixels scaled to 0-1 (verified on labelled samples).
    batch = np.expand_dims(np.asarray(img, dtype="float32") / 255.0, 0)
    probs = model.predict(batch, verbose=0)[0]
    order = np.argsort(probs)[::-1]
    return [(CLASSES[i], float(probs[i])) for i in order]
