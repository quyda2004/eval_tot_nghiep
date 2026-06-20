"""
Module 7 — BASELINE: Template Matching cho OCR biển số.

So sánh với PaddleOCR trên cùng test set.
Dùng HOG character descriptor + nearest neighbor matching.

CHẠY (cùng data với eval_ocr.py):
  python module7_plate_ocr/baseline_template.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import data_path, result_path

import cv2
import csv
import json
import re
import numpy as np
from pathlib import Path


IMG_DIR    = data_path("module7_ocr", "test", "images")
LABELS_CSV = data_path("module7_ocr", "labels.csv")

PLATE_PATTERN = re.compile(r'\d{2}[A-Z]\d?[-.]?\d{4,5}')
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def normalize_plate(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', text.upper().strip())


def char_accuracy(pred: str, gt: str) -> float:
    if not gt:
        return 0.0
    matches = sum(p == g for p, g in zip(pred, gt))
    return matches / max(len(gt), len(pred))


def preprocess_plate(img_bgr, target_h=50):
    """Chuẩn bị ảnh biển số cho template matching."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold để tách nền
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    # Resize giữ tỉ lệ
    h, w = binary.shape
    new_w = int(w * target_h / h)
    return cv2.resize(binary, (new_w, target_h))


def segment_characters(binary_img):
    """Tách từng ký tự bằng vertical projection."""
    proj = binary_img.sum(axis=0)
    in_char = False
    chars   = []
    start   = 0

    for x, val in enumerate(proj):
        if val > 5 and not in_char:
            in_char = True
            start   = x
        elif val <= 5 and in_char:
            in_char = False
            w = x - start
            if 3 < w < 60:  # bỏ quá hẹp/rộng
                chars.append(binary_img[:, start:x])

    return chars


def build_char_templates():
    """Tạo template HOG cho từng ký tự bằng cách render chữ bằng cv2."""
    templates = {}
    char_size = (30, 50)   # (w, h)

    for char in CHARSET:
        img = np.zeros((50, 30), dtype=np.uint8)
        cv2.putText(img, char, (2, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, 255, 2)
        _, binary = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)
        templates[char] = binary.astype(np.float32)

    return templates


def match_char(char_crop, templates):
    """Match 1 ký tự với template — trả về ký tự gần nhất."""
    if char_crop.size == 0:
        return "?"
    crop_r = cv2.resize(char_crop, (30, 50)).astype(np.float32)
    best_char  = "?"
    best_score = -1

    for char, tmpl in templates.items():
        score = cv2.matchTemplate(crop_r, tmpl, cv2.TM_CCOEFF_NORMED)
        s = float(score.max())
        if s > best_score:
            best_score = s
            best_char  = char

    return best_char if best_score > 0.15 else "?"


def run_baseline():
    if not os.path.exists(LABELS_CSV):
        print(f"[ERROR] Chưa có labels: {LABELS_CSV}")
        print("  → Chạy eval_ocr.py trước (cùng dataset)")
        return
    if not os.path.exists(IMG_DIR):
        print(f"[ERROR] Chưa có ảnh: {IMG_DIR}")
        return

    labels = {}
    with open(LABELS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row["image_name"]] = normalize_plate(row["gt_text"])

    templates = build_char_templates()

    total          = 0
    plate_correct  = 0
    char_accs      = []
    regex_match    = 0

    print(f"[Module 7 Baseline] Template Matching trên {len(labels)} ảnh...")

    for img_name, gt_text in labels.items():
        img_path = os.path.join(IMG_DIR, img_name)
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue

        binary = preprocess_plate(img)
        chars  = segment_characters(binary)

        pred_chars = [match_char(c, templates) for c in chars]
        pred       = "".join(pred_chars)
        pred_norm  = normalize_plate(pred)
        gt_norm    = normalize_plate(gt_text)

        is_correct = (pred_norm == gt_norm)
        if is_correct:
            plate_correct += 1
        if PLATE_PATTERN.search(pred):
            regex_match += 1

        char_accs.append(char_accuracy(pred_norm, gt_norm))
        total += 1

    if total == 0:
        print("[ERROR] Không xử lý được ảnh nào.")
        return

    plate_acc  = plate_correct / total
    avg_char   = sum(char_accs) / len(char_accs)
    regex_rate = regex_match / total

    result = {
        "method": "Template Matching + Vertical Projection Segmentation — Baseline",
        "total_images": total,
        "plate_accuracy":    round(plate_acc,  4),
        "char_accuracy_rate": round(avg_char,  4),
        "regex_match_rate":  round(regex_rate, 4),
        "known_weaknesses": [
            "Không chịu được ảnh nghiêng — segmentation sai",
            "Nhạy với nhiễu, nền phức tạp",
            "Template render chữ không khớp với font biển số thực",
            "Không xử lý được ảnh mờ/tối",
        ],
    }

    out = result_path("module7_baseline_template.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n── Kết quả Template Matching Baseline ──")
    print(f"  Plate Accuracy : {plate_acc*100:.1f}%")
    print(f"  Char Accuracy  : {avg_char*100:.1f}%")
    print(f"  Regex Match    : {regex_rate*100:.1f}%")
    print(f"\n  → Đây là baseline để so sánh với PaddleOCR")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    run_baseline()
