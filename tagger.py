from typing import Dict, List
import cv2
import numpy as np
from model_loader import load_weather_model, predict_weather_label

# === Thresholds for baseline ===
BRIGHTNESS_NIGHT_THRESHOLD = 80.0
CONTRAST_FOG_THRESHOLD = 35.0


def _estimate_brightness(gray: np.ndarray) -> float:
    return float(gray.mean())


def _estimate_contrast(gray: np.ndarray) -> float:
    return float(gray.std())


def tag_image(image_path: str, mode: str = "baseline") -> Dict:
    """
    Tag an image using either a simple baseline or an ML model.

    Parameters
    ----------
    image_path : str
    mode : str
        "baseline" -> heuristic brightness/contrast logic
        "ml"        -> use loaded ML weather model

    Returns
    -------
    Dict with weather_tags, object_tags, raw details
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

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

    elif mode == "ml":
        # Ensure model is loaded once
        model = load_weather_model()
        pred = predict_weather_label(image_path)
        weather_tags = [pred["label"]]
        raw_details = {"model": str(model), "confidence": pred["confidence"]}

    else:
        raise ValueError("mode must be 'baseline' or 'ml'")

    return {
        "weather_tags": weather_tags,
        "object_tags": [],
        "raw": raw_details,
    }
