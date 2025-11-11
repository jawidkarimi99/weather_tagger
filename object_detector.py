"""
object_detector.py
------------------
Handles object detection using YOLOv8 (Ultralytics).
Detects people, vehicles, animals, and other COCO-class objects.

Phase 3 – Weather Recognition System
"""

from typing import List, Dict
from ultralytics import YOLO

# Cache the model globally so it loads only once
_model: YOLO | None = None


def load_object_model() -> YOLO:
    """Load YOLOv8 model (nano by default, small optional)."""
    global _model
    if _model is not None:
        return _model

    print("🔹 Loading YOLOv8 object detector...")
    # You can change 'yolov8n.pt' → 'yolov8s.pt' for better accuracy
    _model = YOLO("yolov8n.pt")
    print("✅ YOLOv8 model loaded successfully.")
    return _model


def detect_objects(image_path: str) -> Dict:
    """
    Run YOLOv8 detection on an image and return object labels with confidence scores.

    Parameters
    ----------
    image_path : str
        Path to image file.

    Returns
    -------
    Dict
        {"objects": [{"label": str, "confidence": float}, ...]}
    """
    model = load_object_model()

    # ↓ Lower confidence threshold for broader detections (default=0.25)
    results = model.predict(source=image_path, verbose=False, conf=0.1)

    detected: List[Dict[str, float]] = []
    seen_labels = set()

    # Parse YOLO results
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]

        # Avoid duplicates (keep highest confidence per label)
        if label not in seen_labels:
            seen_labels.add(label)
            detected.append({"label": label, "confidence": round(conf, 2)})

    return {"objects": detected}
