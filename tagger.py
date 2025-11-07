from typing import Dict, List
import cv2
import numpy as np

# === Tunable thresholds (you can adjust these) ===
BRIGHTNESS_NIGHT_THRESHOLD = 80.0    # below this => night
CONTRAST_FOG_THRESHOLD = 35.0        # below this => fog


def _estimate_brightness(gray: np.ndarray) -> float:
    """Return average brightness of a grayscale image (0–255)."""
    return float(gray.mean())


def _estimate_contrast(gray: np.ndarray) -> float:
    """Return standard deviation of pixel values as a simple contrast measure."""
    return float(gray.std())


def tag_image(image_path: str) -> Dict:
    """
    Analyze an image and return tags describing weather and objects.

    Returns:
        {
            "weather_tags": List[str],
            "object_tags": List[str],
            "raw": {
                "brightness": float,
                "contrast": float,
            }
        }
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    brightness = _estimate_brightness(gray)
    contrast = _estimate_contrast(gray)

    weather_tags: List[str] = []

    # Day / Night based on brightness
    if brightness < BRIGHTNESS_NIGHT_THRESHOLD:
        weather_tags.append("night")
    else:
        weather_tags.append("day")

    # Fog / Clear based on contrast
    if contrast < CONTRAST_FOG_THRESHOLD:
        weather_tags.append("fog")
    else:
        weather_tags.append("clear")

    object_tags: List[str] = []  # will be filled later

    raw_details: Dict = {
        "brightness": brightness,
        "contrast": contrast,
    }

    return {
        "weather_tags": weather_tags,
        "object_tags": object_tags,
        "raw": raw_details,
    }
