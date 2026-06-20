import numpy as np


class RedLightDetector:
    """Module 3 — Phát hiện xe vượt đèn đỏ.
    Bước 1: pixel sampling tại tọa độ đèn tín hiệu → is_red?
    Bước 2: nếu đỏ + xe qua stop_line_y → vi phạm.

    Để kích hoạt: điền light_pixel và stop_line_y trong config.py."""

    def __init__(self, light_pixel=None, stop_line_y: int = None):
        self.light_pixel  = light_pixel    # (x, y) tọa độ pixel đèn tín hiệu
        self.stop_line_y  = stop_line_y    # y tọa độ vạch dừng xe (frame gốc)

        self.crossed_ids  = set()
        self.count_batch  = 0

    def is_configured(self) -> bool:
        return self.light_pixel is not None and self.stop_line_y is not None

    # ── Kiểm tra đèn đỏ (pixel sampling) ────────────────────────────────────

    def is_red(self, frame: np.ndarray) -> bool:
        """Đọc màu tại tọa độ đèn → True nếu là màu đỏ."""
        if self.light_pixel is None:
            return False

        x, y = self.light_pixel
        h, w = frame.shape[:2]
        if y >= h or x >= w:
            return False

        y1, y2 = max(0, y - 1), min(h, y + 2)
        x1, x2 = max(0, x - 1), min(w, x + 2)
        region = frame[y1:y2, x1:x2].astype(np.float32)
        b = region[:, :, 0].mean()
        g = region[:, :, 1].mean()
        r = region[:, :, 2].mean()
        return r > 150 and g < 80 and b < 80

    # ── Kiểm tra xe qua vạch ────────────────────────────────────────────────

    def check_violations(
        self,
        ids: np.ndarray,
        boxes: np.ndarray,
        roi_y_start: int,
        red_flag: bool,
    ):
        """Nếu đèn đỏ: kiểm tra từng xe có qua stop_line_y không."""
        if not red_flag or self.stop_line_y is None:
            return
        if ids is None or len(ids) == 0:
            return

        cy_full = ((boxes[:, 1] + boxes[:, 3]) // 2) + roi_y_start

        for i, track_id in enumerate(ids):
            if track_id in self.crossed_ids:
                continue
            if int(cy_full[i]) >= self.stop_line_y:
                self.crossed_ids.add(int(track_id))
                self.count_batch += 1

    # ── Lấy kết quả + reset ─────────────────────────────────────────────────

    def get_batch_result(self) -> dict:
        result = {
            "count_red_light": self.count_batch,
            "red_light_ids":   sorted(self.crossed_ids),
        }
        self._reset()
        return result

    def _reset(self):
        self.count_batch = 0
        self.crossed_ids.clear()
