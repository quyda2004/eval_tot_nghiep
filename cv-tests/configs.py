"""
configs.py — Cấu hình chung cho tất cả module test.
Chỉnh sửa PATHS ở đây, các eval script tự động dùng.
"""
import os
import sys

# ── Root paths ────────────────────────────────────────────────────────────────

TEST_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR  = os.path.dirname(TEST_DIR)
CV_SERVICE   = os.path.join(PROJECT_DIR, "cv-service")

# Thêm cv-service vào sys.path để import được app.modules.*
if CV_SERVICE not in sys.path:
    sys.path.insert(0, CV_SERVICE)

# ── Model paths ───────────────────────────────────────────────────────────────
# Chỉnh lại nếu path model khác

MODELS_DIR   = r"D:\finalllll_tot_nghiep\traffic_system\services\video-service\ai_models"

YOLO_MODEL   = os.path.join(MODELS_DIR, "best.pt")               # YOLOv8s, 4 class
HELMET_MODEL = os.path.join(MODELS_DIR, "helmet", "helmet_best.pt")
PLATE_MODEL  = os.path.join(MODELS_DIR, "plate", "plate_best.pt")  # chưa có

# ── Video test path ───────────────────────────────────────────────────────────

VIDEO_DIR = r"D:\An_traffic_9h\traffic_system\backend\app\video_test"

VIDEO_FILES = {
    "van_phu":      os.path.join(VIDEO_DIR, "Văn Phú.mp4"),
    "van_quan":     os.path.join(VIDEO_DIR, "Văn Quán.mp4"),
    "nguyen_trai":  os.path.join(VIDEO_DIR, "Nguyễn Trãi.mp4"),
    "nga_tu_so":    os.path.join(VIDEO_DIR, "Ngã Tư Sở.mp4"),
    "duong_lang":   os.path.join(VIDEO_DIR, "Đường Láng.mp4"),
}

# ── Class mapping (best.pt — 4 class) ────────────────────────────────────────

CLASS_NAMES = {0: "car", 1: "motorbike", 2: "truck", 3: "bus"}
VEHICLE_CLASSES = [0, 1, 2, 3]  # tất cả class trong best.pt

# ── Data folder — bỏ dataset tải về đây ──────────────────────────────────────
#
# data/
#   module1_vietnam/        ← Roboflow Vietnam Vehicle Detection (yolov8 format)
#   module4_helmet/         ← Roboflow Motorcycle Helmet Detection (yolov8 format)
#   module6_plate/          ← Roboflow Vietnam License Plate (yolov8 format)
#   module7_ocr/            ← Roboflow Viet Nam OCR Plate
#     test/images/          ← ảnh crop biển số
#     labels.csv            ← image_name, gt_text (biển số đúng)
#   module5_redlight/
#     labels.csv            ← video_file, timestamp_sec, is_violation (0/1)
#   module8_wrongway/
#     labels.csv            ← video_file, timestamp_sec, track_id, is_wrong_way (0/1)

DATA_DIR    = os.path.join(TEST_DIR, "data")
RESULTS_DIR = os.path.join(TEST_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def data_path(*parts):
    return os.path.join(DATA_DIR, *parts)

def result_path(name):
    return os.path.join(RESULTS_DIR, name)

def check_model(path, name):
    if not os.path.exists(path):
        print(f"[WARN] {name} không tìm thấy: {path}")
        return False
    return True
