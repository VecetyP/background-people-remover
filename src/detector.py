import cv2
import numpy as np
from ultralytics import YOLO

class PersonDetector:
    def __init__(self, model_name: str = "yolo11m-seg.pt"):
        """
        Initialize the YOLO person detector.
        Uses YOLOv11 Instance Segmentation by default for high precision on
        back-facing people, body silhouettes, and complex orientations.
        """
        self.model = YOLO(model_name)

    def detect_people(self, image_path: str, conf_threshold: float = 0.22):
        """
        Detects all people (class 0 in COCO dataset) in an image.
        Returns a list of dicts with:
          - id: int (1-indexed)
          - box: [x1, y1, x2, y2]
          - conf: float
          - mask: 2D binary numpy mask array matching image dimensions
        """
        results = self.model(image_path, conf=conf_threshold, verbose=False)[0]
        people = []
        person_counter = 1

        if results.boxes is None or len(results.boxes) == 0:
            return people

        h, w = results.orig_shape

        for idx, box in enumerate(results.boxes):
            cls_id = int(box.cls[0].item())
            # Class 0 in COCO is 'person'
            if cls_id == 0:
                xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
                conf = float(box.conf[0].item())

                # Extract pixel segmentation mask if available
                mask_array = None
                if results.masks is not None and len(results.masks) > idx:
                    raw_mask = results.masks[idx].data[0].cpu().numpy()
                    mask_array = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST)

                people.append({
                    "id": person_counter,
                    "box": xyxy,
                    "conf": conf,
                    "mask": mask_array
                })
                person_counter += 1

        return people
