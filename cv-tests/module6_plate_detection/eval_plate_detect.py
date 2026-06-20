"""
Module 6 — Plate Detection: Đánh giá plate_best.pt sau khi train xong Colab.

DATASET:
  Cùng dataset đã dùng khi train (vietnam-license-plate-h8t3n)
  Bỏ vào: cv-tests/data/module6_plate/
  Dùng test split.

CHẠY (sau khi có plate_best.pt):
  python module6_plate_detection/eval_plate_detect.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import PLATE_MODEL, data_path, result_path, check_model

import json
from ultralytics import YOLO

DATA_YAML = data_path("module6_plate", "data.yaml")


def run_eval():
    if not check_model(PLATE_MODEL, "plate_best.pt"):
        print("  → Chưa train model. Chạy colab_train.py trên Google Colab trước.")
        return
    if not os.path.exists(DATA_YAML):
        print(f"[ERROR] Chưa có dataset: {DATA_YAML}")
        print("  → Tải từ Roboflow (vietnam-license-plate-h8t3n), bỏ vào cv-tests/data/module6_plate/")
        return

    print(f"[Module 6] Eval plate_best.pt...")
    model = YOLO(PLATE_MODEL)

    metrics = model.val(
        data=DATA_YAML,
        split="test",
        device="cpu",
        imgsz=640,
        conf=0.25,
        iou=0.5,
        verbose=True,
    )

    result = {
        "model": PLATE_MODEL,
        "dataset": DATA_YAML,
        "mAP50":    round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map),   4),
        "precision": round(float(metrics.box.mp),   4),
        "recall":    round(float(metrics.box.mr),   4),
        "baseline_comparison": {
            "contour_detection_mAP50_estimated": "0.40~0.50",
            "plate_model_mAP50": round(float(metrics.box.map50), 4),
            "target": ">0.85",
        },
    }

    out = result_path("module6_plate_detect_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Plate Detection ──────────────")
    print(f"  mAP@50    : {result['mAP50']}")
    print(f"  mAP@50:95 : {result['mAP50_95']}")
    print(f"  Precision : {result['precision']}")
    print(f"  Recall    : {result['recall']}")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    run_eval()
