"""
model_loader.py
---------------
Handles loading and running the weather classification model.
Initially uses a placeholder (random/fixed prediction) until a real model is trained.
"""

from typing import Dict
import random

WEATHER_CLASSES = ["clear", "cloudy", "fog", "rain", "snow", "night"]

_model = None


def load_weather_model():
    """
    Loads or initializes the weather model.
    For now, this just creates a placeholder; later we’ll load a real CNN.
    """
    global _model
    if _model is not None:
        return _model

    _model = "dummy_model"
    print("✅ Weather model loaded (placeholder)")
    return _model


def predict_weather_label(image_path: str) -> Dict:
    """
    Run inference on an image and return a label + fake confidence.
    Later this will use a real ML model.
    """
    label = random.choice(WEATHER_CLASSES)
    confidence = round(random.uniform(0.6, 0.99), 2)
    return {"label": label, "confidence": confidence}
