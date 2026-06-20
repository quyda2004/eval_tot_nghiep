import os
import numpy as np


class PlateDetector:
    """Module 4 — Detect vị trí biển số xe.
    Cần fine-tune YOLOv8n trên dataset biển số Việt Nam (Roboflow).

    TRẠNG THÁI: Chưa có model — cần train trên Google Colab.
    Sau khi có model: điền PLATE_MODEL_PATH vào cv-service/.env"""

    def __init__(self, model_path: str = None):
        self.model = None
        if model_path and os.path.exists(model_path):
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                print(f"[PlateDetector] Loaded: {model_path}")
            except Exception as e:
                print(f"[PlateDetector] Không thể load model: {e}")
        else:
            if model_path:
                print(f"[PlateDetector] Model chưa có: {model_path} — module tắt.")

    def is_available(self) -> bool:
        return self.model is not None

    def detect(self, frame_roi: np.ndarray, vehicle_boxes: np.ndarray) -> list:
        """Detect biển số trong vùng từng xe.

        Returns:
            list of (plate_crop: np.ndarray, vehicle_box: np.ndarray)
        """
        if self.model is None or vehicle_boxes is None or len(vehicle_boxes) == 0:
            return []

        results = []
        h, w = frame_roi.shape[:2]

        for vbox in vehicle_boxes:
            x1, y1, x2, y2 = vbox
            # Chỉ crop phần dưới của xe (vị trí thường có biển số)
            y_plate_start = y1 + (y2 - y1) * 2 // 3
            vehicle_crop = frame_roi[max(0, y_plate_start):min(h, y2),
                                     max(0, x1):min(w, x2)]
            if vehicle_crop.size == 0:
                continue

            det = self.model(vehicle_crop, verbose=False)
            for r in det:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for pbox in r.boxes.xyxy.cpu().numpy().astype(int):
                    px1, py1, px2, py2 = pbox
                    plate_crop = vehicle_crop[max(0, py1):py2, max(0, px1):px2]
                    if plate_crop.size > 0:
                        results.append((plate_crop, vbox))
                break

        return results
