"""
model_loader.py
---------------
Handles loading and running the weather classification model.
Now uses a real pretrained ResNet18 (ImageNet) via torchvision.
"""

from typing import Dict
import torch
import torchvision.transforms as T
from torchvision import models
from PIL import Image

# Simple tag mapping from ImageNet categories to weather types
# (we’ll refine these later when you have real weather data)
WEATHER_KEYWORDS = {
    # Clear or sunny
    "sun": "clear",
    "sky": "clear",
    "day": "clear",
    "sunlight": "clear",
    "sunbeam": "clear",
    # Cloudy / overcast
    "cloud": "cloudy",
    "overcast": "cloudy",
    # Rain
    "rain": "rain",
    "umbrella": "rain",
    "raincoat": "rain",
    # Snow / ice
    "snow": "snow",
    "ice": "snow",
    "glacier": "snow",
    # Fog / mist / haze
    "fog": "fog",
    "mist": "fog",
    "haze": "fog",
    "smog": "fog",
    # Sand / dust / storm
    "sand": "dust",
    "desert": "dust",
    "storm": "storm",
    "lightning": "storm",
    # Night
    "night": "night",
}

_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

# Define preprocessing pipeline (standard for ImageNet models)
_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


def load_weather_model():
    """Loads the pretrained ResNet18 model."""
    global _model
    if _model is not None:
        return _model

    print("🔹 Loading pretrained ResNet18 model...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval()
    model.to(_device)
    _model = model
    print("✅ Model loaded on", _device)
    return _model


def predict_weather_label(image_path: str) -> Dict:
    """
    Run inference on an image using the pretrained model.
    Returns: {'label': str, 'confidence': float}
    """
    model = load_weather_model()
    img = Image.open(image_path).convert("RGB")
    tensor = _transform(img).unsqueeze(0).to(_device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        conf, cls_id = torch.max(probs, dim=0)
        conf = float(conf.item())
        cls_id = int(cls_id.item())

    # Load ImageNet labels lazily once
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    try:
        import urllib.request
        with urllib.request.urlopen(url) as f:
            labels = [line.strip().decode("utf-8") for line in f.readlines()]
    except Exception:
        labels = [str(i) for i in range(1000)]

    label = labels[cls_id] if cls_id < len(labels) else "unknown"

    # Map raw label to weather category
    mapped = "other"
    for keyword, weather in WEATHER_KEYWORDS.items():
        if keyword in label.lower():
            mapped = weather
            break

    return {"label": mapped, "confidence": round(conf, 2)}
