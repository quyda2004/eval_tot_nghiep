import numpy as np
from ultralytics import solutions


class VehicleDetector:
    """Module 1 — Detect + Track + Speed + Vi phạm tốc độ.
    Dùng YOLOv8s SpeedEstimator với ByteTrack tích hợp sẵn."""

    def __init__(
        self,
        model_path: str,
        meter_per_pixel: float = 0.06,
        device: str = "cpu",
        iou: float = 0.3,
        conf: float = 0.2,
        speed_limit_car: int = 50,
        speed_limit_motor: int = 40,
    ):
        self.speed_tool = solutions.SpeedEstimator(
            model=model_path,
            tracker="bytetrack.yaml",
            verbose=False,
            show=False,
            device=device,
            iou=iou,
            conf=conf,
            meter_per_pixel=meter_per_pixel,
            max_hist=20,
        )
        self.speed_limit_car   = speed_limit_car
        self.speed_limit_motor = speed_limit_motor

        # Kết quả từng frame
        self.ids     = None
        self.boxes   = None
        self.classes = None
        self.speeds  = {}

        # Batch accumulators (reset mỗi 30s)
        self.ids_old              = set()
        self.list_count_car       = []
        self.list_count_motor     = []
        self.list_speed_car       = []
        self.list_speed_motor     = []
        self.count_violation_batch = 0
        self.violation_ids_batch  = set()

    # ── Xử lý mỗi frame ──────────────────────────────────────────────────────

    def process(self, frame_roi: np.ndarray):
        """Detect + track + tính tốc độ. Gọi mỗi frame."""
        self.speed_tool.process(frame_roi)

        if self.speed_tool.track_data is None:
            self.ids = None
            return

        track_data   = self.speed_tool.track_data
        self.speeds  = self.speed_tool.spd
        self.ids     = track_data.id.cpu().numpy().astype(np.int32)
        self.classes = track_data.cls.cpu().numpy().astype(np.int32)
        self.boxes   = track_data.xyxy.cpu().numpy().astype(np.int32)

        car_mask   = (self.classes == 0)
        motor_mask = (self.classes == 1)

        self.list_count_car.append(int(np.sum(car_mask)))
        self.list_count_motor.append(int(np.sum(motor_mask)))

        car_spd, car_v, car_vids     = self._collect_speeds(self.ids[car_mask],   self.speed_limit_car)
        mot_spd, mot_v, mot_vids     = self._collect_speeds(self.ids[motor_mask], self.speed_limit_motor)

        self.list_speed_car.extend(car_spd)
        self.list_speed_motor.extend(mot_spd)
        self.count_violation_batch += car_v + mot_v
        self.violation_ids_batch.update(int(i) for i in car_vids + mot_vids)

    def _collect_speeds(self, new_ids: np.ndarray, speed_limit: int):
        if new_ids.size == 0:
            return [], 0, []
        if self.ids_old:
            new_ids = new_ids[~np.isin(new_ids, list(self.ids_old))]
        if new_ids.size == 0:
            return [], 0, []
        spd_arr = np.array([self.speeds.get(int(i), 0.0) for i in new_ids], dtype=np.float32)
        valid_mask = spd_arr > 0.0
        if not np.any(valid_mask):
            return [], 0, []
        valid_ids    = new_ids[valid_mask]
        valid_speeds = spd_arr[valid_mask]
        self.ids_old.update(valid_ids.tolist())
        viol_mask = valid_speeds > speed_limit
        return valid_speeds.tolist(), int(np.sum(viol_mask)), valid_ids[viol_mask].tolist()

    # ── Lấy kết quả + reset batch ─────────────────────────────────────────────

    def get_batch_result(self) -> dict:
        result = {
            "count_car":       self._avg_count(self.list_count_car),
            "count_motor":     self._avg_count(self.list_count_motor),
            "speed_car":       self._avg_speed(self.list_speed_car),
            "speed_motor":     self._avg_speed(self.list_speed_motor),
            "count_violation": self.count_violation_batch,
            "violation_ids":   sorted(self.violation_ids_batch),
        }
        self._reset()
        return result

    def _reset(self):
        self.list_count_car.clear()
        self.list_count_motor.clear()
        self.list_speed_car.clear()
        self.list_speed_motor.clear()
        self.ids_old.clear()
        self.count_violation_batch = 0
        self.violation_ids_batch.clear()

    @staticmethod
    def _avg_count(lst: list) -> int:
        return (sum(lst) // len(lst)) if lst else 0

    @staticmethod
    def _avg_speed(lst: list) -> int:
        non_zero = [x for x in lst if x > 0]
        return (sum(non_zero) // len(non_zero)) if non_zero else 0
