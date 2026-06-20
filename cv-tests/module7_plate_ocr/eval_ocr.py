"""
Module 7 — Plate OCR: Đánh giá PaddleOCR trên dataset biển số VN.

DATASET CẦN TẢI:
  Roboflow → "Viet Nam OCR Plate" (project: viet-nam-ocr-plate)
  Link: https://universe.roboflow.com/license-plate-reg/viet-nam-ocr-plate
  Format: tải về → lấy folder test/images/

  Tạo file labels.csv: image_name, gt_text
  VD:
    img001.jpg,51A12345
    img002.jpg,29B167890

  Bỏ vào:
    cv-tests/data/module7_ocr/test/images/   ← ảnh crop biển số
    cv-tests/data/module7_ocr/labels.csv     ← ground truth

CÁCH TẠO labels.csv TỪ ROBOFLOW:
  Roboflow export format "OCR" hoặc xem annotation → lấy text label
  Hoặc dùng Roboflow API để download kèm label text

CÀI THƯ VIỆN:
  pip install paddlepaddle paddleocr

CHẠY:
  python module7_plate_ocr/eval_ocr.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'cv-service'))
from configs import data_path, result_path

import csv
import json
import re
import time
from pathlib import Path


IMG_DIR    = data_path("module7_ocr", "test", "images")
LABELS_CSV = data_path("module7_ocr", "labels.csv")

# Regex biển số VN (giống PlateOCR trong cv-service)
PLATE_PATTERN = re.compile(r'\d{2}[A-Z]\d?[-.]?\d{4,5}')


def normalize_plate(text: str) -> str:
    """Chuẩn hóa: bỏ dấu/space, uppercase, bỏ ký tự không hợp lệ."""
    return re.sub(r'[^A-Z0-9]', '', text.upper().strip())


def char_accuracy(pred: str, gt: str) -> float:
    """Tỉ lệ ký tự đúng (Character Accuracy Rate)."""
    if not gt:
        return 0.0
    matches = sum(p == g for p, g in zip(pred, gt))
    return matches / max(len(gt), len(pred))


def run_eval():
    # Load PaddleOCR (import cv-service module)
    try:
        from app.modules.ocr.reader import PlateOCR
        ocr = PlateOCR()
        if not ocr.is_available():
            print("[ERROR] PaddleOCR chưa cài. Chạy: pip install paddlepaddle paddleocr")
            return
    except ImportError:
        print("[ERROR] Không import được PlateOCR từ cv-service")
        return

    if not os.path.exists(LABELS_CSV):
        print(f"[ERROR] Chưa có labels: {LABELS_CSV}")
        print("  → Tạo file labels.csv với format: image_name,gt_text")
        return
    if not os.path.exists(IMG_DIR):
        print(f"[ERROR] Chưa có ảnh test: {IMG_DIR}")
        return

    # Load labels
    labels = {}
    with open(LABELS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["image_name"]] = normalize_plate(row["gt_text"])

    import cv2

    total       = 0
    plate_correct = 0    # Plate Accuracy: đúng hoàn toàn
    char_accs   = []     # Character Accuracy Rate
    regex_match = 0      # Số biển số qua được regex VN
    infer_times = []

    print(f"[Module 7] Đang eval {len(labels)} ảnh biển số...")

    for img_name, gt_text in labels.items():
        img_path = os.path.join(IMG_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"  [SKIP] {img_name} — file không tồn tại")
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        t0   = time.perf_counter()
        pred = ocr.read(img)
        infer_times.append(time.perf_counter() - t0)

        pred_norm = normalize_plate(pred)
        gt_norm   = normalize_plate(gt_text)

        is_correct = (pred_norm == gt_norm)
        car_acc    = char_accuracy(pred_norm, gt_norm)

        if is_correct:
            plate_correct += 1
        if PLATE_PATTERN.search(pred):
            regex_match += 1

        char_accs.append(car_acc)
        total += 1

        if total % 50 == 0:
            print(f"  {total}/{len(labels)} | Plate acc: {plate_correct/total*100:.1f}%")

    if total == 0:
        print("[ERROR] Không xử lý được ảnh nào.")
        return

    plate_acc  = plate_correct / total
    avg_char   = sum(char_accs) / len(char_accs)
    regex_rate = regex_match / total
    avg_infer  = (sum(infer_times) / len(infer_times)) * 1000  # ms

    result = {
        "model": "PaddleOCR (pretrained, lang=en, use_angle_cls=True)",
        "total_images": total,
        "plate_accuracy": round(plate_acc, 4),
        "char_accuracy_rate": round(avg_char, 4),
        "regex_match_rate": round(regex_rate, 4),
        "avg_inference_ms": round(avg_infer, 1),
        "baseline_comparison": {
            "template_matching_plate_acc": "0.40~0.50",
            "paddleocr_plate_acc": round(plate_acc, 4),
            "template_matching_char_acc": "~0.60",
            "paddleocr_char_acc": round(avg_char, 4),
        },
    }

    out = result_path("module7_ocr_eval.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Plate OCR (PaddleOCR) ───────")
    print(f"  Tổng ảnh test     : {total}")
    print(f"  Plate Accuracy    : {plate_acc*100:.1f}%  (đúng hoàn toàn)")
    print(f"  Char Accuracy     : {avg_char*100:.1f}%  (tỉ lệ ký tự đúng)")
    print(f"  Regex Match Rate  : {regex_rate*100:.1f}%  (qua được regex VN)")
    print(f"  Inference time    : {avg_infer:.1f} ms/ảnh")
    print(f"\n  vs Baseline (Template Matching):")
    print(f"    Plate Acc: ~40-50%  →  {plate_acc*100:.1f}%  (+{plate_acc*100-45:.0f} điểm)")
    print(f"    Char Acc : ~60%     →  {avg_char*100:.1f}%  (+{avg_char*100-60:.0f} điểm)")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    run_eval()
