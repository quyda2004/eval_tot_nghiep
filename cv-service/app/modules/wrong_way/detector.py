import numpy as np
from collections import deque


class WrongWayDetector:
    """Module 6 — Phát hiện xe đi ngược chiều.
    Dựa trên lịch sử tọa độ tracking — không cần model thêm.

    TRẠNG THÁI: Chưa implement logic — cần cấu hình hướng hợp lệ từng đường.
    Để bật: điền valid_direction trong config.py."""

    def __init__(self, valid_direction: tuple = None, min_frames: int = 8):
        """
        valid_direction: (dx, dy) hướng di chuyển hợp lệ
            (1, 0)  = xe đi từ trái sang phải
            (-1, 0) = xe đi từ phải sang trái
            (0, 1)  = xe đi từ trên xuống dưới
            (0, -1) = xe đi từ dưới lên trên
        min_frames: số frame tối thiểu cần có lịch sử trước khi phán đoán
        """
        self.valid_direction = valid_direction
        self.min_frames      = min_frames
        self.track_history: dict[int, deque] = {}  # {track_id: deque of (cx,cy)}
        self.wrong_way_ids   = set()
        self.count_batch     = 0

    def is_configured(self) -> bool:
        return self.valid_direction is not None

    def update(self, ids: np.ndarray, boxes: np.ndarray):
        """Cập nhật history vị trí + phát hiện ngược chiều. Gọi mỗi frame."""
        if not self.is_configured() or ids is None or len(ids) == 0:
            return

        for i, track_id in enumerate(ids):
            cx = int((boxes[i][0] + boxes[i][2]) // 2)
            cy = int((boxes[i][1] + boxes[i][3]) // 2)

            if track_id not in self.track_history:
                self.track_history[track_id] = deque(maxlen=self.min_frames)
            self.track_history[track_id].append((cx, cy))

            history = self.track_history[track_id]
            if len(history) < self.min_frames:
                continue

            # Vector hướng di chuyển thực tế
            dx = history[-1][0] - history[0][0]
            dy = history[-1][1] - history[0][1]

            if not self._is_valid_direction(dx, dy):
                if int(track_id) not in self.wrong_way_ids:
                    self.wrong_way_ids.add(int(track_id))
                    self.count_batch += 1

    def _is_valid_direction(self, dx: float, dy: float) -> bool:
        """So sánh hướng thực tế với hướng hợp lệ bằng dot product."""
        vdx, vdy = self.valid_direction
        dot = dx * vdx + dy * vdy
        magnitude = (dx**2 + dy**2) ** 0.5
        if magnitude < 5:           # xe đứng yên, bỏ qua
            return True
        return dot > 0              # cùng chiều → hợp lệ

    def get_batch_result(self) -> dict:
        result = {
            "count_wrong_way": self.count_batch,
            "wrong_way_ids":   sorted(self.wrong_way_ids),
        }
        self._reset()
        return result

    def _reset(self):
        self.count_batch = 0
        self.wrong_way_ids.clear()
        self.track_history.clear()
