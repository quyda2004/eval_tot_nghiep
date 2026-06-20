import numpy as np
import cv2
from typing import Any, Dict
from app.core.config import get_threshold_for_road


def convert_frame_to_byte(img: np.ndarray) -> bytes:
    if img is not None:
        try:
            _, jpeg = cv2.imencode(".jpg", img)
            return jpeg.tobytes()
        except Exception as e:
            print(f"Lỗi chuyển frame sang bytes: {e}")
    return None


def avg_none_zero_batch(car_counts, car_speeds, motor_counts, motor_speeds):
    def _avg(lst):
        non_zero = [x for x in lst if x > 1]
        return (sum(non_zero) // len(non_zero)) if non_zero else 0

    return (
        _avg(car_counts),
        _avg(car_speeds),
        _avg(motor_counts),
        _avg(motor_speeds),
    )


def enrich_info_with_thresholds(data: Dict[str, Any], road_name: str) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return data
    threshold = get_threshold_for_road(road_name)
    try:
        count_car   = int(data.get("count_car",   0) or 0)
        count_motor = int(data.get("count_motor", 0) or 0)
        speed_car   = float(data.get("speed_car",   0) or 0)
        speed_motor = float(data.get("speed_motor", 0) or 0)
        total = count_car + count_motor

        if total > threshold["c2"]:
            density_status, density = "Tắc nghẽn", "tac"
        elif total > threshold["c1"]:
            density_status, density = "Đông đúc", "c2"
        elif total > threshold["v"]:
            density_status, density = "Đông đúc nhẹ", "c1"
        else:
            density_status, density = "Thông thoáng", "v"

        avg_speed = (speed_car + speed_motor) / 2 if (speed_car or speed_motor) else 0
        speed_status = "Nhanh chóng" if avg_speed >= threshold["v"] else "Chậm chạp"

        data.update({
            "density":        density,
            "density_status": density_status,
            "speed_status":   speed_status,
            "thresholds":     threshold,
            "count_total":    total,
        })
    except Exception:
        pass
    return data
