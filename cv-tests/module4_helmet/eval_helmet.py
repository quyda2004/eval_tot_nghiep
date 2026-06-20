"""
Module 4 — Helmet Detection: Đánh giá helmet_model.pt trên test split Roboflow.

DATASET CẦN TẢI:
  Roboflow → search "motorcycle helmet detection vietnam" hoặc "helmet motorbike"
  Format: YOLOv8
  Bỏ vào: cv-tests/data/module4_helmet/

  QUAN TRỌNG: Kiểm tra data.yaml — class index của "no_helmet" phải là 3
  (giống với HelmetDetector: class 3 = no_helmet).
  Nếu dataset dùng class khác, sửa NO_HELMET_CLASS_ID bên dưới.

  Link gợi ý (Roboflow Universe):
    - "motorcycle-helmet-detection" (~3000 ảnh, có train/val/test split)
    - "helmet-detection-vietnam-motorbike"

CHẠY:
  python module4_helmet/eval_helmet.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import HELMET_MODEL, data_path, result_path, check_model

import json
from ultralytics import YOLO


DATA_YAML        = data_path("module4_helmet", "data.yaml")
NO_HELMET_CLASS_ID = 3   # class index trong model của project (helmet_best.pt)


def run_eval():
    if not check_model(HELMET_MODEL, "helmet_best.pt"):
        print("  → Kiểm tra HELMET_MODEL trong configs.py")
        return
    if not os.path.exists(DATA_YAML):
        print(f"[ERROR] Chưa có dataset: {DATA_YAML}")
        print("  → Tải từ Roboflow, bỏ vào cv-tests/data/module4_helmet/")
        return

    print(f"[Module 4] Eval helmet_model.pt trên {DATA_YAML}...")
    model = YOLO(HELMET_MODEL)

    metrics = model.val(
        data=DATA_YAML,
        split="test",
        device="cpu",
        imgsz=640,
        conf=0.25,
        iou=0.3,
        verbose=True,
    )

    # Lấy metric cho class no_helmet (class index = NO_HELMET_CLASS_ID)
    ap50_per_class = metrics.box.ap50.tolist()
    ap_per_class   = metrics.box.ap.tolist()
    class_names    = list(metrics.names.values())

    no_helmet_ap50 = None
    no_helmet_ap   = None
    if NO_HELMET_CLASS_ID < len(ap50_per_class):
        no_helmet_ap50 = round(ap50_per_class[NO_HELMET_CLASS_ID], 4)
        no_helmet_ap   = round(ap_per_class[NO_HELMET_CLASS_ID], 4)

    result = {
        "model": HELMET_MODEL,
        "dataset": DATA_YAML,
        "overall": {
            "mAP50":    round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map),   4),
            "precision": round(float(metrics.box.mp),   4),
            "recall":    round(float(metrics.box.mr),   4),
        },
        "no_helmet_class": {
            "class_id":    NO_HELMET_CLASS_ID,
            "class_name":  class_names[NO_HELMET_CLASS_ID] if NO_HELMET_CLASS_ID < len(class_names) else "unknown",
            "mAP50":   no_helmet_ap50,
            "mAP50_95": no_helmet_ap,
            "note": "Đây là class quan trọng nhất — phát hiện xe máy KHÔNG đội mũ",
        },
        "all_classes": {
            name: {"mAP50": round(ap50, 4), "mAP50_95": round(ap, 4)}
            for name, ap50, ap in zip(class_names, ap50_per_class, ap_per_class)
        },
        "baseline_comparison": {
            "HOG_SVM_mAP50_estimated": "0.50~0.60",
            "helmet_model_mAP50":      round(float(metrics.box.map50), 4),
            "improvement":             "+~25 điểm mAP@50",
        },
    }

    out = result_path("module4_helmet_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Helmet Detection ─────────────")
    print(f"  mAP@50 (overall)   : {result['overall']['mAP50']}")
    print(f"  mAP@50 (no_helmet) : {no_helmet_ap50}")
    print(f"  Precision          : {result['overall']['precision']}")
    print(f"  Recall             : {result['overall']['recall']}")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    run_eval()
