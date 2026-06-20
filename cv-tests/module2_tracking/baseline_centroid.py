"""
Module 2 — TRACKING: So sánh ByteTrack vs Centroid Tracking Baseline.

Chạy cả hai tracker trên cùng video, đo:
  - Số unique ID được gán (ByteTrack ít hơn = ít ID switch hơn)
  - Số ID switch ước tính (khi cùng 1 xe được gán 2 ID khác nhau)
  - Không cần dataset label sẵn — chỉ cần video của project

CHẠY:
  python module2_tracking/baseline_centroid.py --video "path/to/video.mp4"

GHI CHÚ:
  Để có MOTA/IDF1 chính xác, cần label UA-DETRAC (xem eval_ua_detrac.py).
  Script này cho kết quả nhanh để so sánh định tính trên video của project.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import YOLO_MODEL, VIDEO_FILES, result_path, check_model

import cv2
import json
import argparse
import time
import numpy as np
from collections import OrderedDict
from ultralytics import YOLO
from scipy.spatial import distance as dist


# ── Centroid Tracker (Baseline) ───────────────────────────────────────────────

class CentroidTracker:
    """Baseline đơn giản: gán ID theo khoảng cách Euclidean tâm bbox."""

    def __init__(self, max_disappeared=10):
        self.next_id       = 0
        self.objects       = OrderedDict()   # id → centroid
        self.disappeared   = OrderedDict()   # id → frames không thấy
        self.max_disappeared = max_disappeared
        self.id_switches   = 0
        self.all_ids_seen  = set()

    def register(self, centroid):
        self.objects[self.next_id]    = centroid
        self.disappeared[self.next_id] = 0
        self.all_ids_seen.add(self.next_id)
        self.next_id += 1

    def deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]

    def update(self, bboxes):
        if len(bboxes) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        new_centroids = np.array([
            [(x1 + x2) // 2, (y1 + y2) // 2]
            for x1, y1, x2, y2 in bboxes
        ])

        if len(self.objects) == 0:
            for c in new_centroids:
                self.register(c)
        else:
            oids = list(self.objects.keys())
            obj_cents = np.array(list(self.objects.values()))
            D = dist.cdist(obj_cents, new_centroids)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > 80:   # quá xa → không match
                    continue
                oid = oids[row]
                self.objects[oid]    = new_centroids[col]
                self.disappeared[oid] = 0
                used_rows.add(row); used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                oid = oids[row]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)

            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self.register(new_centroids[col])

        return self.objects


# ── Main comparison ───────────────────────────────────────────────────────────

def run_comparison(video_path: str, max_frames: int = 600):
    if not check_model(YOLO_MODEL, "best.pt"):
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được video: {video_path}")
        return

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 25
    print(f"[Module 2] Video: {video_path} | FPS={fps_video:.0f}")

    # Load YOLO + ByteTrack (cách hệ thống đang dùng)
    model_bytetrack = YOLO(YOLO_MODEL)

    # Load YOLO + Centroid (baseline)
    model_centroid  = YOLO(YOLO_MODEL)
    ct              = CentroidTracker(max_disappeared=15)

    bytetrack_ids_all = set()
    centroid_ids_all  = set()

    bytetrack_times = []
    centroid_times  = []

    frame_count = 0
    cap2 = cv2.VideoCapture(video_path)  # second reader for centroid

    while frame_count < max_frames:
        ret1, frame1 = cap.read()
        ret2, frame2 = cap2.read()
        if not ret1 or not ret2:
            break

        frame1 = cv2.resize(frame1, (600, 400))
        frame2 = cv2.resize(frame2, (600, 400))

        # ── ByteTrack ─────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        res_bt = model_bytetrack.track(
            frame1, persist=True, tracker="bytetrack.yaml",
            conf=0.2, iou=0.3, verbose=False
        )
        bytetrack_times.append(time.perf_counter() - t0)

        if res_bt[0].boxes.id is not None:
            ids = res_bt[0].boxes.id.cpu().numpy().astype(int)
            bytetrack_ids_all.update(ids.tolist())

        # ── Centroid Tracking ──────────────────────────────────────────────────
        t0 = time.perf_counter()
        res_ct = model_centroid.predict(
            frame2, conf=0.2, iou=0.3, verbose=False
        )
        centroids_input = []
        if len(res_ct[0].boxes) > 0:
            bbs = res_ct[0].boxes.xyxy.cpu().numpy().astype(int)
            centroids_input = bbs.tolist()
        ct.update(centroids_input)
        centroid_times.append(time.perf_counter() - t0)
        centroid_ids_all = ct.all_ids_seen.copy()

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"  Frame {frame_count}/{max_frames} | BT IDs: {len(bytetrack_ids_all)} | CT IDs: {len(centroid_ids_all)}")

    cap.release()
    cap2.release()

    bt_fps = 1 / (sum(bytetrack_times) / len(bytetrack_times)) if bytetrack_times else 0
    ct_fps = 1 / (sum(centroid_times)  / len(centroid_times))  if centroid_times  else 0

    result = {
        "video": video_path,
        "frames_processed": frame_count,
        "bytetrack": {
            "unique_ids_assigned": len(bytetrack_ids_all),
            "avg_fps": round(bt_fps, 1),
            "note": "Ít ID hơn = ít ID switch hơn = tracking tốt hơn",
        },
        "centroid_baseline": {
            "unique_ids_assigned": len(centroid_ids_all),
            "avg_fps": round(ct_fps, 1),
            "note": "ID switch nhiều hơn vì không có Kalman filter dự đoán vị trí khi bị che",
        },
        "id_switch_reduction": max(0, len(centroid_ids_all) - len(bytetrack_ids_all)),
        "interpretation": (
            f"ByteTrack gán {len(bytetrack_ids_all)} ID, "
            f"Centroid gán {len(centroid_ids_all)} ID cho cùng {frame_count} frame. "
            f"Chênh lệch ~{max(0, len(centroid_ids_all) - len(bytetrack_ids_all))} ID "
            "là ID switch ước tính của baseline."
        ),
    }

    out = result_path("module2_tracking_comparison.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả so sánh Tracking ─────────────")
    print(f"  {'Tracker':<20} {'Unique IDs':>12} {'FPS':>8}")
    print(f"  {'ByteTrack (hệ thống)':<20} {len(bytetrack_ids_all):>12} {bt_fps:>7.1f}")
    print(f"  {'Centroid (baseline)':<20} {len(centroid_ids_all):>12} {ct_fps:>7.1f}")
    print(f"\n  ID switch ước tính: {result['id_switch_reduction']} lần")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=list(VIDEO_FILES.values())[0])
    ap.add_argument("--frames", type=int, default=600,
                    help="Số frame (~30s @ 20fps)")
    args = ap.parse_args()
    run_comparison(args.video, args.frames)
