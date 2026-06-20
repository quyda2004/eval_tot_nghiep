"""
Module 8 — Wrong Way Detection: Đánh giá rule-based direction vector.

MODULE NÀY RULE-BASED — cần:
  1. Cấu hình valid_direction cho từng video (hướng xe hợp lệ)
  2. Gán nhãn tay ~10-15 sự kiện xe đi ngược chiều
  3. Chạy → Precision/Recall/F1

CÁCH XÁC ĐỊNH valid_direction:
  - Mở video, quan sát phần lớn xe đi theo hướng nào
  - (1, 0)  = xe đi từ trái → phải (dx dương)
  - (-1, 0) = xe đi từ phải → trái (dx âm)
  - (0, 1)  = xe đi từ trên → dưới (dy dương, ít gặp)
  - (0, -1) = xe đi từ dưới → trên (dy âm, camera nhìn thẳng)
  - Có thể dùng tuple chuẩn hóa VD: (0.8, 0.2) nếu góc nghiêng

CÁCH TẠO GROUND TRUTH:
  - Tìm video YouTube "xe đi ngược chiều Hà Nội" hoặc dùng video project
  - Ghi timestamp giây khi thấy xe đi ngược chiều rõ ràng
  - Điền vào data/module8_wrongway/labels.csv

CHẠY:
  python module8_wrongway/eval_wrongway.py --video "path/video.mp4"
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
from ultralytics import YOLO

try:
    from app.modules.wrong_way.detector import WrongWayDetector
    print("[OK] Import WrongWayDetector thành công")
except ImportError as e:
    print(f"[ERROR] {e}")
    sys.exit(1)


# ── Config từng video — ĐIỀN VÀO ĐÂY ─────────────────────────────────────────
VIDEO_CONFIGS = {
    "Đường Láng.mp4":  {"valid_direction": (1, 0)},    # xe đi trái→phải
    "Nguyễn Trãi.mp4": {"valid_direction": (1, 0)},
    "Văn Phú.mp4":      {"valid_direction": None},      # chưa config
    "Văn Quán.mp4":     {"valid_direction": None},
    "Ngã Tư Sở.mp4":   {"valid_direction": None},      # giao lộ — phức tạp
}

LABELS_CSV = data_path("module8_wrongway", "labels.csv")


def load_labels(csv_path, video_name):
    violations = set()
    if not os.path.exists(csv_path):
        print(f"[WARN] Chưa có labels: {csv_path}")
        print("  → Copy labels_sample.csv → labels.csv rồi điền thông tin thực")
        return violations
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["video_file"] == video_name and row["is_wrong_way"] == "1":
                violations.add(int(row["timestamp_sec"]))
    return violations


def run_eval(video_path: str, tolerance_sec: int = 5):
    if not check_model(YOLO_MODEL, "best.pt"):
        return
    if not os.path.exists(video_path):
        print(f"[ERROR] Video không tồn tại: {video_path}")
        return

    video_name = os.path.basename(video_path)
    cfg        = VIDEO_CONFIGS.get(video_name, {})
    valid_dir  = cfg.get("valid_direction")

    if valid_dir is None:
        print(f"[WARN] Chưa config valid_direction cho '{video_name}'")
        print("  → Điền VIDEO_CONFIGS trong eval_wrongway.py")
        print("  Script vẫn chạy nhưng sẽ không detect vi phạm.")

    gt_violations = load_labels(LABELS_CSV, video_name)
    print(f"[Module 8] Video: {video_name} | valid_dir={valid_dir} | GT: {len(gt_violations)} sự kiện")

    model      = YOLO(YOLO_MODEL)
    ww_detect  = WrongWayDetector(valid_direction=valid_dir, min_frames=8)

    cap         = cv2.VideoCapture(video_path)
    fps         = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_count = 0
    detected_ts = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame     = cv2.resize(frame, (600, 400))
        timestamp = frame_count / fps

        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          conf=0.2, iou=0.3, verbose=False)

        ids = boxes = None
        if res[0].boxes.id is not None:
            ids   = res[0].boxes.id.cpu().numpy().astype(np.int32)
            boxes = res[0].boxes.xyxy.cpu().numpy().astype(np.int32)

        prev_count = ww_detect.count_batch
        ww_detect.update(ids, boxes)

        if ww_detect.count_batch > prev_count:
            detected_ts.append(timestamp)

        frame_count += 1
        if frame_count % 200 == 0:
            print(f"  Frame {frame_count} | {timestamp:.0f}s | found: {len(detected_ts)}")

    cap.release()

    # ── Tính Precision / Recall ────────────────────────────────────────────────
    tp = fp = fn = 0
    matched_gt = set()

    for det_ts in detected_ts:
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
        "valid_direction": valid_dir,
        "gt_violations": len(gt_violations),
        "detected": len(detected_ts),
        "TP": tp, "FP": fp, "FN": fn,
        "precision":  round(precision, 4),
        "recall":     round(recall, 4),
        "f1_score":   round(f1, 4),
        "latency_frames": 8,
        "latency_sec": round(8 / fps, 2),
        "known_limitations": [
            "Cần 8 frame lịch sử trước khi phán đoán (latency ~0.4s @ 20fps)",
            "Xe quay đầu có thể bị nhầm là ngược chiều",
            "Giao lộ (rẽ ngang) chưa được xử lý",
        ],
    }

    out = result_path("module8_wrongway_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Wrong Way Detection ──────────")
    print(f"  GT violations : {len(gt_violations)}")
    print(f"  Detected      : {len(detected_ts)}")
    print(f"  TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision  : {precision:.4f}")
    print(f"  Recall     : {recall:.4f}")
    print(f"  F1-Score   : {f1:.4f}")
    print(f"  Latency    : ~{round(8/fps, 2)}s (8 frames)")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tolerance", type=int, default=5)
    args = ap.parse_args()
    run_eval(args.video, args.tolerance)
