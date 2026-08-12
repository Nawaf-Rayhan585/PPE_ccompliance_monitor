"""
Wraps the Ultralytics YOLO model. Handles loading + running inference
on a single image/frame and returns clean, mapped detections.
"""

import os
from ultralytics import YOLO
from utils import map_class


class PPEDetector:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. "
                f"Download a PPE-trained YOLO model and place it there, "
                f"or update MODEL_PATH in .env. See README.md."
            )
        self.model = YOLO(model_path)
        self.raw_names = self.model.names  # id -> raw class name from the model

    def detect(self, image, conf_threshold: float = 0.5):
        """
        Runs detection on a single image (numpy array, BGR).
        Returns list of dicts: {box:[x1,y1,x2,y2], raw_class, mapped_class, conf}
        Only returns detections >= conf_threshold.
        """
        results = self.model.predict(image, conf=conf_threshold, verbose=False)
        detections = []

        if not results:
            return detections

        result = results[0]
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            raw_name = self.raw_names.get(cls_id, str(cls_id))
            xyxy = box.xyxy[0].tolist()

            detections.append({
                "box": xyxy,
                "raw_class": raw_name,
                "mapped_class": map_class(raw_name),
                "conf": conf,
            })

        return detections
