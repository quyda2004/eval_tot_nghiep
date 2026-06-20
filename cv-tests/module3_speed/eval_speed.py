"""
Module 3 — Speed Estimation: So sánh tốc độ hệ thống vs ground truth.

CÁCH LẤY GROUND TRUTH (không cần thiết bị):
  Dùng video dashcam YouTube có hiển thị tốc độ GPS trên màn hình (HUD speedometer).
  VD: search "dashcam Hà Nội tốc độ" → tải clip → xem từng giây ghi tốc độ hiện thị.

  Sau đó điền vào file: cv-tests/data/module3_speed/ground_truth.csv
    timestamp_sec, gt_speed_kmh
    5, 32
    10, 45
    15, 28
    ...

CHẠY:
  python module3_speed/eval_speed.py --video path/to/dashcam.mp4

GHI CHÚ:
  meter_per_pixel cần calibrate riêng cho mỗi camera/góc quay.
  Cách calibrate: chọn 2 điểm có khoảng cách thực biết trước → đo pixel distance.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import YOLO_MODEL, data_path, result_path, check_model

import cv2
import csv
import json
import argparse
import numpy as np
import time
from ultralytics import solutions


GT_CSV = data_path("module3_speed", "ground_truth.csv")


def load_ground_truth(csv_path):
    gt = {}
    if not os.path.exists(csv_path):
        print(f"[WARN] Chưa có ground truth: {csv_path}")
        return gt
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt[int(row["timestamp_sec"])] = float(row["gt_speed_kmh"])
    return gt


def run_eval(video_path: str, meter_per_pixel: float = 0.06):
    if not check_model(YOLO_MODEL, "best.pt"):
        return
    if not os.path.exists(video_path):
        print(f"[ERROR] Video không tồn tại: {video_path}")
        return

    gt = load_ground_truth(GT_CSV)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    speed_estimator = solutions.SpeedEstimator(
        model=YOLO_MODEL,
        tracker="bytetrack.yaml",
        verbose=False,
        show=False,
        device="cpu",
        conf=0.2,
        iou=0.3,
        meter_per_pixel=meter_per_pixel,
        max_hist=20,
    )

    print(f"[Module 3] Video: {video_path} | meter_per_pixel={meter_per_pixel}")

    pred_speeds   = []   # [(timestamp_sec, speed)]
    frame_count   = 0
    process_times = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame       = cv2.resize(frame, (600, 400))
        timestamp   = frame_count / fps

        t0 = time.perf_counter()
        speed_estimator.process(frame)
        process_times.append(time.perf_counter() - t0)

        if speed_estimator.spd:
            for tid, spd in speed_estimator.spd.items():
                if spd > 0:
                    pred_speeds.append((timestamp, spd))

        frame_count += 1

    cap.release()

    avg_fps = 1 / (sum(process_times) / len(process_times)) if process_times else 0

    # ── So sánh với ground truth nếu có ──────────────────────────────────────
    comparison = []
    if gt and pred_speeds:
        for gt_ts, gt_spd in gt.items():
            # Lấy tốc độ trung bình trong window ±2 giây quanh timestamp GT
            window = [s for ts, s in pred_speeds if abs(ts - gt_ts) <= 2]
            pred   = (sum(window) / len(window)) if window else None
            comparison.append({
                "timestamp_sec": gt_ts,
                "gt_speed":   gt_spd,
                "pred_speed": round(pred, 1) if pred else None,
                "error":      round(abs(pred - gt_spd), 1) if pred else None,
            })

    mae  = None
    rmse = None
    acc5 = None  # % sai số trong ±5 km/h
    if comparison:
        errors  = [c["error"] for c in comparison if c["error"] is not None]
        if errors:
            mae  = round(sum(errors) / len(errors), 2)
            rmse = round((sum(e**2 for e in errors) / len(errors)) ** 0.5, 2)
            acc5 = round(sum(1 for e in errors if e <= 5) / len(errors) * 100, 1)

    result = {
        "video": video_path,
        "meter_per_pixel": meter_per_pixel,
        "frames_processed": frame_count,
        "avg_fps": round(avg_fps, 1),
        "total_speed_samples": len(pred_speeds),
        "avg_detected_speed": round(sum(s for _, s in pred_speeds) / len(pred_speeds), 1) if pred_speeds else None,
        "ground_truth_comparison": comparison,
        "MAE_kmh":  mae,
        "RMSE_kmh": rmse,
        "accuracy_within_5kmh_pct": acc5,
        "calibration_note": (
            f"meter_per_pixel={meter_per_pixel} — cần calibrate riêng cho từng camera. "
            "Cách calibrate: đo 2 điểm khoảng cách thực biết trước → pixel_dist → ratio."
        ),
    }

    out = result_path("module3_speed_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Speed Estimation ─────────────")
    print(f"  FPS trung bình      : {avg_fps:.1f}")
    print(f"  Số mẫu tốc độ đo   : {len(pred_speeds)}")
    if mae is not None:
        print(f"  MAE                : {mae} km/h")
        print(f"  RMSE               : {rmse} km/h")
        print(f"  Accuracy ±5 km/h  : {acc5}%")
    else:
        print("  [WARN] Chưa có ground truth → chưa tính MAE/RMSE")
        print(f"  → Tạo file: {GT_CSV}")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path dashcam video")
    ap.add_argument("--meter_per_pixel", type=float, default=0.06)
    args = ap.parse_args()
    run_eval(args.video, args.meter_per_pixel)
