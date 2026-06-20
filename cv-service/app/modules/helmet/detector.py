import os
import numpy as np


class HelmetDetector:
    """Module 2 — Phát hiện xe máy không đội mũ bảo hiểm.
    Crop phần đầu xe máy → YOLO inference → class 3 = no_helmet."""

    def __init__(self, model_path: str = None):
        self.model = None
        if model_path and os.path.exists(model_path):
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                print(f"[HelmetDetector] Loaded: {model_path}")
            except Exception as e:
                print(f"[HelmetDetector] Không thể load model: {e}")

        self.checked_ids        = set()
        self.no_helmet_ids_batch = set()
        self.count_batch        = 0

    def is_available(self) -> bool:
        return self.model is not None

    # ── Detect mỗi frame ──────────────────────────────────────────────────────

    def detect(self, frame_roi: np.ndarray, motor_boxes: np.ndarray, motor_ids: np.ndarray):
        """Chạy helmet detection trên từng xe máy chưa kiểm tra trong chu kỳ."""
        if self.model is None or len(motor_boxes) == 0:
            return

        h, w = frame_roi.shape[:2]

        for box, track_id in zip(motor_boxes, motor_ids):
            if int(track_id) in self.checked_ids:
                continue

            x1, y1, x2, y2 = box
            y2_crop = min(h, y1 + (y2 - y1) // 2)   # chỉ lấy nửa trên (vùng đầu)
            crop = frame_roi[max(0, y1):y2_crop, max(0, x1):min(w, x2)]

            if crop.size == 0:
                continue

            results = self.model(crop, verbose=False)
            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                detected_cls = r.boxes.cls.cpu().numpy().astype(int)
                if 3 in detected_cls:          # 3 = no_helmet
                    self.count_batch += 1
                    self.no_helmet_ids_batch.add(int(track_id))
                self.checked_ids.add(int(track_id))
                break

    # ── Lấy kết quả + reset ───────────────────────────────────────────────────

    def get_batch_result(self) -> dict:
        result = {
            "count_no_helmet": self.count_batch,
            "no_helmet_ids":   sorted(self.no_helmet_ids_batch),
        }
        self._reset()
        return result

    def _reset(self):
        self.count_batch = 0
        self.no_helmet_ids_batch.clear()
        self.checked_ids.clear()
