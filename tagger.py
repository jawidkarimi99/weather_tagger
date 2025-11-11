"""
tagger.py
----------
Main tagging module for the Weather Recognition System.

Supports two modes:
- baseline : simple brightness/contrast heuristic
- ml        : pretrained ResNet18 model for weather classification
"""

from typing import Dict, List
import cv2
import numpy as np
from model_loader import load_weather_model, predict_weather_label
from object_detector import load_object_model, detect_objects


# === Thresholds for baseline mode ===
BRIGHTNESS_NIGHT_THRESHOLD = 80.0
CONTRAST_FOG_THRESHOLD = 35.0


def _estimate_brightness(gray: np.ndarray) -> float:
    """Return the average brightness of a grayscale image."""
    return float(gray.mean())


def _estimate_contrast(gray: np.ndarray) -> float:
    """Return the standard deviation of pixel values as contrast."""
    return float(gray.std())


def tag_image(image_path: str, mode: str = "baseline") -> Dict:
    """
    Analyze an image and return tags describing weather and objects.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    mode : str
        "baseline" -> heuristic brightness/contrast logic
        "ml"        -> pretrained ResNet18 weather classifier

    Returns
    -------
    Dict with keys:
        - weather_tags : list of weather-related tags
        - object_tags  : list of detected objects (future phases)
        - raw          : internal metrics or model confidence
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    # ---------- Baseline heuristic mode ----------
    if mode == "baseline":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = _estimate_brightness(gray)
        contrast = _estimate_contrast(gray)

        weather_tags: List[str] = []
        weather_tags.append("night" if brightness <
                            BRIGHTNESS_NIGHT_THRESHOLD else "day")
        weather_tags.append("fog" if contrast <
                            CONTRAST_FOG_THRESHOLD else "clear")

        raw_details = {"brightness": brightness, "contrast": contrast}

    # ---------- Machine-learning mode ----------
    elif mode == "ml":
        model = load_weather_model()
        result = predict_weather_label(image_path)
        label = result["label"]
        conf = result["confidence"]

        weather_tags = [label]
        raw_details = {"model": "ResNet18", "confidence": conf}

    else:
        raise ValueError("mode must be 'baseline' or 'ml'")

# --- Object Detection (Phase 3) ---
    object_result = detect_objects(image_path)
    object_tags = [o["label"] for o in object_result["objects"]]

    return {
        "weather_tags": weather_tags,
        "object_tags": object_tags,
        "raw": raw_details,
    }
