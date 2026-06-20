import os
from dotenv import load_dotenv
import numpy as np
from typing import Dict, TypedDict

load_dotenv()

APP_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVICE_DIR  = os.path.dirname(APP_DIR)       # cv-service/
SERVICES_DIR = os.path.dirname(SERVICE_DIR)   # services/ hoặc thư mục cha


class Settings:
    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017/transportation_system")


settings = Settings()

# ── Video sources ─────────────────────────────────────────────────────────────

_VIDEO_DIR = os.getenv(
    "VIDEO_DIR",
    r"D:\An_traffic_9h\traffic_system\backend\app\video_test",
)
VIDEO_DIR = _VIDEO_DIR

VIDEO_FILES = [
    os.path.join(_VIDEO_DIR, "Văn Phú.mp4"),
    os.path.join(_VIDEO_DIR, "Văn Quán.mp4"),
    os.path.join(_VIDEO_DIR, "Nguyễn Trãi.mp4"),
    os.path.join(_VIDEO_DIR, "Ngã Tư Sở.mp4"),
    os.path.join(_VIDEO_DIR, "Đường Láng.mp4"),
]

RTSP_SOURCES = [
    os.getenv("RTSP_VAN_PHU"),
    os.getenv("RTSP_VAN_QUAN"),
    os.getenv("RTSP_NGUYEN_TRAI"),
    os.getenv("RTSP_NGA_TU_SO"),
    os.getenv("RTSP_DUONG_LANG"),
]


def get_video_sources() -> list:
    return [rtsp if rtsp else video for rtsp, video in zip(RTSP_SOURCES, VIDEO_FILES)]


# ── Model paths (dùng chung với video-service, không cần copy file) ───────────

_vs_models = os.path.join(
    r"D:\finalllll_tot_nghiep\traffic_system\services\video-service",
    "ai_models",
)

_default_model = os.getenv("MODEL_PATH", os.path.join(_vs_models, "best.pt"))
MODEL_PATH: str = _default_model

_default_helmet = os.getenv("HELMET_MODEL_PATH", os.path.join(_vs_models, "helmet", "helmet_best.pt"))
HELMET_MODEL_PATH: str = _default_helmet if os.path.exists(_default_helmet) else None

_default_plate = os.getenv("PLATE_MODEL_PATH", os.path.join(_vs_models, "plate", "plate_best.pt"))
PLATE_MODEL_PATH: str = _default_plate if os.path.exists(_default_plate) else None

DEVICE: str = os.getenv("DEVICE", "cpu")

# ── ROI regions (thứ tự: Văn Phú, Văn Quán, Nguyễn Trãi, Ngã Tư Sở, Đường Láng) ──

REGIONS = [
    np.array([[50, 400], [50, 320], [390, 130], [550, 220], [480, 400]]),
    np.array([[140, 400], [400, 200], [550, 200], [530, 400]]),
    np.array([[50, 400], [50, 340], [400, 125], [530, 185], [470, 400]]),
    np.array([[230, 400], [90, 260], [350, 200], [600, 320], [600, 400]]),
    np.array([[50, 400], [50, 265], [370, 130], [540, 130], [490, 400]]),
]

METER_PER_PIXELS = [0.05, 0.15, 0.42, 0.15, 0.1]

# ── Traffic thresholds ────────────────────────────────────────────────────────


class RoadThreshold(TypedDict):
    v: int
    c1: int
    c2: int


TRAFFIC_THRESHOLDS: Dict[str, RoadThreshold] = {
    "Đường Láng":  {"v": 13, "c1": 17, "c2": 26},
    "Ngã Tư Sở":   {"v": 17, "c1": 45, "c2": 57},
    "Nguyễn Trãi": {"v": 30, "c1": 25, "c2": 35},
    "Văn Quán":    {"v": 10, "c1": 10, "c2": 17},
    "Văn Phú":     {"v": 15, "c1": 18, "c2": 26},
}

DEFAULT_THRESHOLD: RoadThreshold = {"v": 15, "c1": 15, "c2": 25}


def get_threshold_for_road(road_name: str) -> RoadThreshold:
    return TRAFFIC_THRESHOLDS.get(road_name, DEFAULT_THRESHOLD)


# ── Speed limits ──────────────────────────────────────────────────────────────


class SpeedLimit(TypedDict):
    car: int
    motor: int


SPEED_LIMITS: Dict[str, SpeedLimit] = {
    "Đường Láng":  {"car": 50, "motor": 40},
    "Ngã Tư Sở":   {"car": 50, "motor": 40},
    "Nguyễn Trãi": {"car": 60, "motor": 50},
    "Văn Quán":    {"car": 40, "motor": 30},
    "Văn Phú":     {"car": 40, "motor": 30},
}

DEFAULT_SPEED_LIMIT: SpeedLimit = {"car": 50, "motor": 40}


def get_speed_limit(road_name: str) -> SpeedLimit:
    return SPEED_LIMITS.get(road_name, DEFAULT_SPEED_LIMIT)


def get_traffic_light_config(road_name: str) -> dict:
    return {"light_pixel": None, "stop_line_y": None}


# ── Wrong-way directions ──────────────────────────────────────────────────────
# (dx, dy): (1,0)=trái→phải, (-1,0)=phải→trái, (0,1)=trên→dưới, (0,-1)=dưới→trên
# None = module tắt cho đường đó

VALID_DIRECTIONS: Dict[str, tuple] = {
    "Văn Phú":     None,
    "Văn Quán":    None,
    "Nguyễn Trãi": None,
    "Ngã Tư Sở":   None,
    "Đường Láng":  None,
}


def get_valid_direction(road_name: str):
    return VALID_DIRECTIONS.get(road_name, None)


# ── Compat alias (analysis files dùng settings_metric_transport) ──────────────


class _SettingCompat:
    REGIONS = REGIONS
    PATH_VIDEOS = VIDEO_FILES
    METER_PER_PIXELS = METER_PER_PIXELS
    MODELS_PATH = MODEL_PATH
    DEVICE = DEVICE

    @classmethod
    def get_sources(cls) -> list:
        return get_video_sources()


settings_metric_transport = _SettingCompat()
