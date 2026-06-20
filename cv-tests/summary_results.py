"""
Tổng hợp kết quả tất cả module — in bảng so sánh Baseline vs Hệ Thống.

CHẠY SAU KHI ĐÃ EVAL TẤT CẢ MODULE:
  python summary_results.py

Tự động đọc từ cv-tests/results/*.json → in bảng cho luận văn.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from configs import RESULTS_DIR

import json
from pathlib import Path


def load_json(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(v, pct=False, decimals=3):
    if v is None:
        return "N/A"
    if pct:
        return f"{float(v)*100:.1f}%"
    return f"{float(v):.{decimals}f}"


def run_summary():
    print("=" * 72)
    print("  BẢNG TỔNG HỢP KẾT QUẢ — CV SERVICE MODULES")
    print("=" * 72)

    # ── Module 1 — Vehicle Detection ─────────────────────────────────────────
    m1 = load_json("module1_yolo_eval.json")
    m1b = load_json("module1_baseline_hog.json")

    print("\n📦 Module 1 — Vehicle Detection")
    print(f"  {'Metric':<20} {'Baseline (HOG)':<18} {'YOLOv8s (Hệ thống)'}")
    print(f"  {'mAP@50':<20} {'~15-20%':<18} {fmt(m1['mAP50'] if m1 else None)}")
    print(f"  {'mAP@50:95':<20} {'~8-12%':<18} {fmt(m1['mAP50_95'] if m1 else None)}")
    print(f"  {'Precision':<20} {'Thấp':<18} {fmt(m1['precision'] if m1 else None)}")
    print(f"  {'Recall':<20} {'Thấp':<18} {fmt(m1['recall'] if m1 else None)}")
    print(f"  {'FPS (CPU)':<20} {'~45 (kém acc)':<18} {'~20'}")

    # ── Module 2 — Tracking ───────────────────────────────────────────────────
    m2 = load_json("module2_tracking_comparison.json")

    print("\n📦 Module 2 — Vehicle Tracking")
    print(f"  {'Metric':<20} {'Baseline (Centroid)':<18} {'ByteTrack (Hệ thống)'}")
    if m2:
        bt_ids = m2['bytetrack']['unique_ids_assigned']
        ct_ids = m2['centroid_baseline']['unique_ids_assigned']
        bt_fps = m2['bytetrack']['avg_fps']
        ct_fps = m2['centroid_baseline']['avg_fps']
        idsw   = m2['id_switch_reduction']
        print(f"  {'Unique IDs gán':<20} {ct_ids:<18} {bt_ids}")
        print(f"  {'ID Switch giảm':<20} {'—':<18} {idsw} lần")
        print(f"  {'FPS':<20} {ct_fps:<18} {bt_fps}")
    else:
        print("  [Chưa có kết quả — chạy module2_tracking/baseline_centroid.py]")

    # ── Module 3 — Speed ──────────────────────────────────────────────────────
    m3 = load_json("module3_speed_eval.json")

    print("\n📦 Module 3 — Speed Estimation")
    print(f"  {'Metric':<20} {'Baseline (Manual)':<18} {'Pixel Displacement'}")
    if m3 and m3.get("MAE_kmh") is not None:
        print(f"  {'MAE (km/h)':<20} {'N/A':<18} {m3['MAE_kmh']}")
        print(f"  {'RMSE (km/h)':<20} {'N/A':<18} {m3['RMSE_kmh']}")
        print(f"  {'Acc ±5km/h':<20} {'N/A':<18} {m3['accuracy_within_5kmh_pct']}%")
    else:
        print("  [Cần ground truth dashcam — xem module3_speed/eval_speed.py]")
    print(f"  {'Baseline note':<20} Cần radar/GPS")

    # ── Module 4 — Helmet ─────────────────────────────────────────────────────
    m4  = load_json("module4_helmet_eval.json")
    m4b = load_json("module4_baseline_hog_svm.json")

    print("\n📦 Module 4 — Helmet Detection")
    print(f"  {'Metric':<20} {'Baseline (HOG+SVM)':<18} {'YOLOv8 helmet_model'}")
    b_prec = fmt(m4b['no_helmet_class']['precision'] if m4b else None)
    b_rec  = fmt(m4b['no_helmet_class']['recall']    if m4b else None)
    b_f1   = fmt(m4b['no_helmet_class']['f1_score']  if m4b else None)
    h_map  = fmt(m4['overall']['mAP50'] if m4 else None)
    h_prec = fmt(m4['overall']['precision'] if m4 else None)
    h_rec  = fmt(m4['overall']['recall']    if m4 else None)
    print(f"  {'mAP@50':<20} {'~0.50-0.60':<18} {h_map}")
    print(f"  {'Precision':<20} {b_prec:<18} {h_prec}")
    print(f"  {'Recall':<20} {b_rec:<18} {h_rec}")
    print(f"  {'F1-Score':<20} {b_f1:<18} {'N/A (dùng mAP)'}")

    # ── Module 5 — Red Light ──────────────────────────────────────────────────
    m5 = load_json("module5_redlight_eval.json")

    print("\n📦 Module 5 — Red Light Violation")
    print(f"  {'Metric':<20} {'Baseline (Thủ công)':<18} {'BGR Pixel Sampling'}")
    if m5:
        print(f"  {'Precision':<20} {'Thấp/0':<18} {fmt(m5['precision'])}")
        print(f"  {'Recall':<20} {'Thấp/0':<18} {fmt(m5['recall'])}")
        print(f"  {'F1-Score':<20} {'0':<18} {fmt(m5['f1_score'])}")
    else:
        print("  [Cần gán nhãn tay — xem module5_redlight/eval_redlight.py]")

    # ── Module 6 — Plate Detection ────────────────────────────────────────────
    m6 = load_json("module6_plate_detect_eval.json")

    print("\n📦 Module 6 — Plate Detection")
    print(f"  {'Metric':<20} {'Baseline (Contour)':<18} {'YOLOv8n plate_model'}")
    if m6:
        print(f"  {'mAP@50':<20} {'~0.40-0.50':<18} {fmt(m6['mAP50'])}")
        print(f"  {'Precision':<20} {'Thấp':<18} {fmt(m6['precision'])}")
        print(f"  {'Recall':<20} {'Trung bình':<18} {fmt(m6['recall'])}")
    else:
        print("  [Chưa có model — train trên Colab trước: module6_plate_detection/colab_train.py]")

    # ── Module 7 — Plate OCR ──────────────────────────────────────────────────
    m7  = load_json("module7_ocr_eval.json")
    m7b = load_json("module7_baseline_template.json")

    print("\n📦 Module 7 — Plate OCR")
    print(f"  {'Metric':<20} {'Baseline (Template)':<18} {'PaddleOCR'}")
    b_pa = fmt(m7b['plate_accuracy']    if m7b else None, pct=True)
    b_ca = fmt(m7b['char_accuracy_rate'] if m7b else None, pct=True)
    h_pa = fmt(m7['plate_accuracy']     if m7  else None, pct=True)
    h_ca = fmt(m7['char_accuracy_rate'] if m7  else None, pct=True)
    h_ms = m7['avg_inference_ms'] if m7 else "N/A"
    print(f"  {'Plate Accuracy':<20} {b_pa:<18} {h_pa}")
    print(f"  {'Char Accuracy':<20} {b_ca:<18} {h_ca}")
    print(f"  {'Inference (ms)':<20} {'~5ms':<18} {h_ms}ms")

    # ── Module 8 — Wrong Way ──────────────────────────────────────────────────
    m8 = load_json("module8_wrongway_eval.json")

    print("\n📦 Module 8 — Wrong Way Detection")
    print(f"  {'Metric':<20} {'Baseline (Thủ công)':<18} {'Direction Vector'}")
    if m8:
        print(f"  {'Precision':<20} {'Thấp/0':<18} {fmt(m8['precision'])}")
        print(f"  {'Recall':<20} {'Thấp/0':<18} {fmt(m8['recall'])}")
        print(f"  {'F1-Score':<20} {'0':<18} {fmt(m8['f1_score'])}")
        print(f"  {'Latency':<20} {'N/A':<18} {m8['latency_sec']}s")
    else:
        print("  [Cần gán nhãn tay — xem module8_wrongway/eval_wrongway.py]")

    # ── Checklist ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  CHECKLIST — Những việc cần làm tiếp")
    print("=" * 72)

    checks = [
        ("Module 1 eval_yolo",    m1  is not None,  "Tải Vietnam Vehicle dataset từ Roboflow"),
        ("Module 1 baseline_hog", m1b is not None,  "python module1_vehicle_detection/baseline_hog.py --video <video>"),
        ("Module 2 tracking",     m2  is not None,  "python module2_tracking/baseline_centroid.py --video <video>"),
        ("Module 3 speed",        m3 and m3.get("MAE_kmh") is not None,  "Tạo ground_truth.csv từ dashcam video"),
        ("Module 4 eval_helmet",  m4  is not None,  "Tải Motorcycle Helmet dataset từ Roboflow"),
        ("Module 4 baseline_svm", m4b is not None,  "python module4_helmet/baseline_hog_svm.py"),
        ("Module 5 redlight",     m5  is not None,  "Gán nhãn tay labels.csv + config light_pixel"),
        ("Module 6 plate detect", m6  is not None,  "Train plate_best.pt trên Google Colab"),
        ("Module 7 ocr eval",     m7  is not None,  "Tải Viet Nam OCR Plate dataset từ Roboflow"),
        ("Module 7 baseline",     m7b is not None,  "python module7_plate_ocr/baseline_template.py"),
        ("Module 8 wrongway",     m8  is not None,  "Gán nhãn tay labels.csv + config valid_direction"),
    ]

    for name, done, todo in checks:
        status = "✅" if done else "❌"
        print(f"  {status} {name:<25} {'DONE' if done else todo}")

    print()


if __name__ == "__main__":
    run_summary()
