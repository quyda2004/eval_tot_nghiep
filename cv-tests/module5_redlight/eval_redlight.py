"""
Module 5 — Red Light Violation: Đánh giá rule-based detector.

VÌ MODULE NÀY RULE-BASED (không có model), cần:
  1. Video có cảnh đèn đỏ + xe vượt đèn
  2. Gán nhãn tay: frame nào có xe vượt (xem labels_sample.csv)
  3. Chạy script → so sánh detector output vs ground truth

CÁCH TẠO GROUND TRUTH:
  - Mở video bằng VLC/VirtualDub
  - Xem từng đoạn, ghi lại timestamp giây khi xe vượt đèn đỏ
  - Điền vào data/module5_redlight/labels.csv (xem labels_sample.csv)

  Chỉ cần ~20-30 sự kiện vi phạm là đủ để tính Precision/Recall.

CONFIG CẦN ĐIỀN (từng video khác nhau):
  - light_pixel: (x, y) tọa độ pixel đèn tín hiệu trong frame 600x400
  - stop_line_y: y pixel của vạch dừng xe (frame gốc)

CHẠY:
  python module5_redlight/eval_redlight.py --video "path/video.mp4"
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'cv-service'))
from configs import YOLO_MODEL, data_path, result_path, check_model

import cv2
import csv
import json
import argparse
import numpy as np
import time
from ultralytics import YOLO

# Import module từ cv-service
try:
    from app.modules.red_light.detector import RedLightDetector
    from app.modules.vehicle.detector import VehicleDetector
    print("[OK] Import từ cv-service thành công")
except ImportError as e:
    print(f"[ERROR] Không import được cv-service modules: {e}")
    sys.exit(1)


# ── Config cho từng video — ĐIỀN VÀO ĐÂY ─────────────────────────────────────
VIDEO_CONFIGS = {
    "Ngã Tư Sở.mp4": {
        "light_pixel": None,   # VD: (320, 50) — pixel đèn tín hiệu trong frame 600x400
        "stop_line_y": None,   # VD: 280 — y pixel vạch dừng xe
    },
    # Thêm video khác nếu cần
}

LABELS_CSV = data_path("module5_redlight", "labels.csv")


def load_labels(csv_path, video_name):
    """Load ground truth labels cho 1 video."""
    violations = set()   # set of timestamp_sec có vi phạm
    if not os.path.exists(csv_path):
        print(f"[WARN] Chưa có labels: {csv_path}")
        print("  → Copy labels_sample.csv → labels.csv rồi điền thông tin thực")
        return violations
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["video_file"] == video_name and row["is_violation"] == "1":
                violations.add(int(row["timestamp_sec"]))
    return violations


def run_eval(video_path: str, tolerance_sec: int = 3):
    """
    Chạy RedLightDetector trên video, so sánh với ground truth.
    tolerance_sec: window (±giây) để match detection với GT event.
    """
    if not check_model(YOLO_MODEL, "best.pt"):
        return
    if not os.path.exists(video_path):
        print(f"[ERROR] Video không tồn tại: {video_path}")
        return

    video_name = os.path.basename(video_path)
    cfg = VIDEO_CONFIGS.get(video_name, {})
    light_pixel = cfg.get("light_pixel")
    stop_line_y = cfg.get("stop_line_y")

    if light_pixel is None or stop_line_y is None:
        print(f"[WARN] Chưa config light_pixel/stop_line_y cho '{video_name}'")
        print("  → Điền VIDEO_CONFIGS trong eval_redlight.py")
        print("  Script vẫn chạy nhưng sẽ không detect vi phạm.")

    gt_violations = load_labels(LABELS_CSV, video_name)
    print(f"[Module 5] Video: {video_name} | GT violations: {len(gt_violations)} sự kiện")

    model      = YOLO(YOLO_MODEL)
    red_detect = RedLightDetector(light_pixel=light_pixel, stop_line_y=stop_line_y)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    detected_timestamps = []   # timestamp giây khi phát hiện vi phạm
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame     = cv2.resize(frame, (600, 400))
        timestamp = frame_count / fps

        # Detect xe
        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          conf=0.2, iou=0.3, verbose=False)

        ids = boxes = None
        if res[0].boxes.id is not None:
            ids   = res[0].boxes.id.cpu().numpy().astype(np.int32)
            boxes = res[0].boxes.xyxy.cpu().numpy().astype(np.int32)

        is_red = red_detect.is_red(frame)
        prev_count = red_detect.count_batch
        red_detect.check_violations(ids, boxes, roi_y_start=130, red_flag=is_red)

        if red_detect.count_batch > prev_count:
            detected_timestamps.append(timestamp)

        frame_count += 1
        if frame_count % 300 == 0:
            print(f"  Frame {frame_count} | {timestamp:.0f}s | violations found: {len(detected_timestamps)}")

    cap.release()

    # ── Tính Precision / Recall ────────────────────────────────────────────────
    tp = fp = fn = 0
    matched_gt = set()

    for det_ts in detected_timestamps:
        matched = False
        for gt_ts in gt_violations:
            if abs(det_ts - gt_ts) <= tolerance_sec and gt_ts not in matched_gt:
                tp += 1
                matched_gt.add(gt_ts)
                matched = True
                break
        if not matched:
            fp += 1

    fn = len(gt_violations) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    result = {
        "video": video_name,
        "gt_violations": len(gt_violations),
        "detected_violations": len(detected_timestamps),
        "TP": tp, "FP": fp, "FN": fn,
        "precision":  round(precision, 4),
        "recall":     round(recall, 4),
        "f1_score":   round(f1, 4),
        "tolerance_sec": tolerance_sec,
        "config_note": f"light_pixel={light_pixel}, stop_line_y={stop_line_y}",
    }

    out = result_path("module5_redlight_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Red Light Detection ──────────")
    print(f"  GT violations : {len(gt_violations)}")
    print(f"  Detected      : {len(detected_timestamps)}")
    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision     : {precision:.4f}")
    print(f"  Recall        : {recall:.4f}")
    print(f"  F1-Score      : {f1:.4f}")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tolerance", type=int, default=3,
                    help="Tolerance ±giây để match detection vs GT (default=3)")
    args = ap.parse_args()
    run_eval(args.video, args.tolerance)
