"""
Module 1 — Vehicle Detection: Đánh giá YOLOv8s (best.pt) trên dataset Vietnam.

DATASET CẦN TẢI:
  Roboflow → tìm "Vietnam Vehicle Detection" hoặc "Vietnam Traffic"
  Format: YOLOv8 (có data.yaml + train/valid/test folders)
  Bỏ vào: cv-tests/data/module1_vietnam/

  Link gợi ý:
    https://universe.roboflow.com → search "vietnam vehicle detection"
    Chọn dataset có class: car, motorbike/motorcycle, truck, bus

  QUAN TRỌNG: Dataset phải có đúng 4 class và thứ tự phải khớp với best.pt
  (car=0, motorbike=1, truck=2, bus=3). Kiểm tra data.yaml trước khi chạy.

CHẠY:
  cd cv-tests
  python module1_vehicle_detection/eval_yolo.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import YOLO_MODEL, data_path, result_path, check_model

import json
from ultralytics import YOLO


DATA_YAML = data_path("module1_vietnam", "data.yaml")


def run_eval():
    if not check_model(YOLO_MODEL, "best.pt"):
        return
    if not os.path.exists(DATA_YAML):
        print(f"[ERROR] Chưa có dataset: {DATA_YAML}")
        print("  → Tải dataset từ Roboflow, bỏ vào cv-tests/data/module1_vietnam/")
        return

    print(f"[Module 1] Đang eval {YOLO_MODEL} trên {DATA_YAML}...")
    model = YOLO(YOLO_MODEL)

    metrics = model.val(
        data=DATA_YAML,
        split="test",       # dùng test split
        device="cpu",
        imgsz=640,
        conf=0.2,
        iou=0.3,
        verbose=True,
    )

    result = {
        "model": YOLO_MODEL,
        "dataset": DATA_YAML,
        "mAP50":    round(float(metrics.box.map50),  4),
        "mAP50_95": round(float(metrics.box.map),    4),
        "precision": round(float(metrics.box.mp),    4),
        "recall":    round(float(metrics.box.mr),    4),
        # per-class
        "per_class_mAP50": {
            name: round(float(v), 4)
            for name, v in zip(
                metrics.names.values(),
                metrics.box.ap50.tolist()
            )
        },
    }

    out = result_path("module1_yolo_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả ──────────────────────────────")
    print(f"  mAP@50      : {result['mAP50']}")
    print(f"  mAP@50:95   : {result['mAP50_95']}")
    print(f"  Precision   : {result['precision']}")
    print(f"  Recall      : {result['recall']}")
    print(f"  Per-class mAP@50:")
    for cls, v in result["per_class_mAP50"].items():
        print(f"    {cls:<12}: {v}")
    print(f"\n  Đã lưu: {out}")


if __name__ == "__main__":
    run_eval()
