"""
Module 6 — Plate Detection: Script train trên Google Colab.

COPY TOÀN BỘ FILE NÀY VÀO COLAB (1 cell) → RUN.

DATASET:
  Roboflow → "Vietnam License Plate" (tên project: vietnam-license-plate-h8t3n)
  Link: https://universe.roboflow.com/tran-ngoc-xuan-tin-k15-hcm-dpuid/vietnam-license-plate-h8t3n
  → Cần Roboflow API key (free account)

SAU KHI TRAIN:
  - Download file best.pt từ runs/detect/train/weights/best.pt
  - Đổi tên thành plate_best.pt
  - Copy vào: D:\\finalllll_tot_nghiep\\traffic_system\\services\\video-service\\ai_models\\plate\\
  - Điền PLATE_MODEL_PATH trong cv-service/.env

CLASS TRONG DATASET:
  Dataset chỉ có 1 class: "license-plate" (class 0)
  PlateDetector trong cv-service detect bbox → crop → gửi sang OCR
"""

# ════════════════════════════════════════════════════════════════════════════
# COLAB CELL 1 — Cài thư viện
# ════════════════════════════════════════════════════════════════════════════
"""
!pip install ultralytics roboflow -q
"""

# ════════════════════════════════════════════════════════════════════════════
# COLAB CELL 2 — Download dataset từ Roboflow
# ════════════════════════════════════════════════════════════════════════════
"""
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")   # <-- thay bằng key của bạn
project = rf.workspace().project("vietnam-license-plate-h8t3n")
dataset = project.version(1).download("yolov8")

print("Dataset location:", dataset.location)
print("Data YAML:", dataset.location + "/data.yaml")
"""

# ════════════════════════════════════════════════════════════════════════════
# COLAB CELL 3 — Train YOLOv8n
# ════════════════════════════════════════════════════════════════════════════
"""
from ultralytics import YOLO

# Dùng YOLOv8n — nhỏ gọn, đủ nhanh cho plate detection
model = YOLO("yolov8n.pt")

results = model.train(
    data=dataset.location + "/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device="cuda",        # Colab GPU
    project="plate_train",
    name="v1",
    # Augmentation cho ảnh biển số
    hsv_h=0.015,
    hsv_s=0.4,
    hsv_v=0.3,
    degrees=10,           # rotation nhẹ — biển số thường gần ngang
    translate=0.1,
    scale=0.4,
    shear=2,
    perspective=0.0005,
    flipud=0.0,
    fliplr=0.0,           # không flip ngang — biển số có chiều
    mosaic=1.0,
    mixup=0.0,
)
print("Training done. Best model:", results.save_dir)
"""

# ════════════════════════════════════════════════════════════════════════════
# COLAB CELL 4 — Validate trên test split
# ════════════════════════════════════════════════════════════════════════════
"""
metrics = model.val(
    data=dataset.location + "/data.yaml",
    split="test",
    conf=0.25,
    iou=0.5,
)

print(f"mAP@50    : {metrics.box.map50:.4f}")
print(f"mAP@50:95 : {metrics.box.map:.4f}")
print(f"Precision : {metrics.box.mp:.4f}")
print(f"Recall    : {metrics.box.mr:.4f}")

# Target: mAP@50 > 0.85
"""

# ════════════════════════════════════════════════════════════════════════════
# COLAB CELL 5 — Download model về máy
# ════════════════════════════════════════════════════════════════════════════
"""
import shutil
from google.colab import files

# Copy best.pt ra thư mục hiện tại
best_path = "plate_train/v1/weights/best.pt"
shutil.copy(best_path, "plate_best.pt")
files.download("plate_best.pt")
"""

# ════════════════════════════════════════════════════════════════════════════
# COLAB CELL 6 — Test nhanh trên 1 ảnh biển số
# ════════════════════════════════════════════════════════════════════════════
"""
import cv2
from ultralytics import YOLO

model = YOLO("plate_best.pt")

# Thay bằng ảnh xe có biển số
test_img = "/path/to/test_car.jpg"
results = model(test_img, conf=0.25)
results[0].show()   # hiển thị bbox biển số

for box in results[0].boxes:
    print(f"Confidence: {box.conf.item():.3f} | BBox: {box.xyxy.tolist()}")
"""

# ════════════════════════════════════════════════════════════════════════════
# GHI CHÚ — Sau khi có plate_best.pt
# ════════════════════════════════════════════════════════════════════════════
"""
Bước tiếp theo sau khi train xong:

1. Chạy eval trên test split:
   python cv-tests/module6_plate_detection/eval_plate_detect.py

2. Cài PaddleOCR (nếu chưa có):
   pip install paddlepaddle paddleocr

3. Test pipeline đầy đủ Plate Detection + OCR:
   python cv-tests/module7_plate_ocr/eval_ocr.py

4. Bật module trong cv-service:
   Điền PLATE_MODEL_PATH trong cv-service/.env
"""

if __name__ == "__main__":
    print("File này chứa các cell Colab để copy vào Google Colab.")
    print("Không chạy trực tiếp — hãy copy từng cell vào Colab notebook.")
