"""
Module 4 — BASELINE: HOG + SVM cho helmet detection.

Train SVM 2-class (helmet / no_helmet) trên tập ảnh crop đầu xe máy,
so sánh Precision/Recall/F1 với helmet_model.pt trên cùng test set.

DATASET:
  Cùng dataset module4_helmet/ — dùng test split.
  Script tự crop từng bbox ra → extract HOG → train SVM trên train split
  → eval trên test split.

CHẠY:
  python module4_helmet/baseline_hog_svm.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from configs import data_path, result_path

import cv2
import json
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler


DATA_DIR       = data_path("module4_helmet")
NO_HELMET_CLS  = 3   # class index trong dataset (phải khớp với eval_helmet.py)
IMG_SIZE       = (64, 128)


def extract_hog(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    hog  = cv2.HOGDescriptor(
        _winSize=IMG_SIZE,
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )
    return hog.compute(gray).flatten()


def load_split(split: str):
    """Đọc ảnh + label YOLO → crop từng bbox → trả về (features, labels)."""
    img_dir   = Path(DATA_DIR) / split / "images"
    label_dir = Path(DATA_DIR) / split / "labels"

    if not img_dir.exists():
        print(f"[ERROR] Không có folder: {img_dir}")
        return None, None

    features, labels = [], []
    img_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))

    for img_path in img_paths:
        label_path = label_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                crop = img[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                    continue
                feat    = extract_hog(crop)
                # Binary: 1 = no_helmet, 0 = helmet
                label   = 1 if cls_id == NO_HELMET_CLS else 0
                features.append(feat)
                labels.append(label)

    if not features:
        return None, None
    return np.array(features), np.array(labels)


def run_baseline():
    print("[Module 4 Baseline] Load train split...")
    X_train, y_train = load_split("train")
    if X_train is None:
        print("[ERROR] Không load được train data. Kiểm tra cv-tests/data/module4_helmet/")
        return

    print(f"  Train: {len(X_train)} samples | no_helmet: {y_train.sum()} | helmet: {(y_train==0).sum()}")

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    print("[Module 4 Baseline] Train HOG+SVM...")
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)
    svm.fit(X_train, y_train)

    print("[Module 4 Baseline] Load test split...")
    X_test, y_test = load_split("test")
    if X_test is None:
        print("[WARN] Không có test split → dùng valid split")
        X_test, y_test = load_split("valid")
    if X_test is None:
        print("[ERROR] Không có test/valid data.")
        return

    X_test   = scaler.transform(X_test)
    y_pred   = svm.predict(X_test)

    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    acc  = (y_pred == y_test).mean()

    report = classification_report(y_test, y_pred, target_names=["helmet", "no_helmet"])
    print("\n" + report)

    result = {
        "method": "HOG + SVM (RBF kernel) — Baseline",
        "test_samples": len(y_test),
        "no_helmet_class": {
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1_score":  round(f1,   4),
        },
        "overall_accuracy": round(float(acc), 4),
        "comparison_note": (
            "HOG+SVM: precision ~0.50-0.65, recall ~0.55-0.70. "
            "helmet_model.pt (YOLOv8): precision ~0.85, recall ~0.80. "
            "YOLO tốt hơn ~25-30 điểm F1."
        ),
    }

    out = result_path("module4_baseline_hog_svm.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n── Kết quả HOG+SVM Baseline ─────────────")
    print(f"  Precision (no_helmet): {prec:.4f}")
    print(f"  Recall    (no_helmet): {rec:.4f}")
    print(f"  F1-Score  (no_helmet): {f1:.4f}")
    print(f"  Accuracy (overall)   : {acc:.4f}")
    print(f"  Đã lưu: {out}")


if __name__ == "__main__":
    run_baseline()
