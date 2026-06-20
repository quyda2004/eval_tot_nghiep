import os
import sys
import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"
os.environ["OPENCV_VIDEOIO_PRIORITY_DSHOW"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from app.api.routes import router
from app.api.test_routes import test_router
from app.api import state
from app.db.connection import init_database, close_database
from app.db.snapshot_logger import snapshot_logger_loop
from app.core.config import MODEL_PATH, HELMET_MODEL_PATH

_SERVICE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(
    title="CV Service",
    description="Thu thập dữ liệu từ camera/video — YOLOv8 detect + track + speed + violations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    print("=" * 60)
    print("[cv-service] Khoi dong...")
    print(f"[cv-service] Detection model: {MODEL_PATH}")
    print(f"[cv-service] Helmet model:    {HELMET_MODEL_PATH or 'khong co'}")
    print("=" * 60)

    # 1. Kết nối MongoDB
    state.db_connected = await init_database()

    # 2. Khởi tạo YOLO multiprocessing
    from app.analysis.AnalyzeOnRoadForMultiProcessing import AnalyzeOnRoadForMultiprocessing
    state.analyzer = AnalyzeOnRoadForMultiprocessing()
    state.analyzer.run_multiprocessing()
    print(f"[cv-service] YOLO dang chay cho: {state.analyzer.names}")

    # 3. Snapshot logger (đẩy vào MongoDB mỗi 30s)
    asyncio.create_task(
        snapshot_logger_loop(state.analyzer.shared_data, state.analyzer.names, interval=30)
    )


@app.on_event("shutdown")
async def shutdown():
    if state.analyzer:
        state.analyzer.cleanup_processes()
    await close_database()


# ── Static UI ────────────────────────────────────────────────────────────────

_static_dir = os.path.join(_SERVICE_DIR, "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/ui", include_in_schema=False)
async def serve_ui():
    return FileResponse(os.path.join(_static_dir, "index.html"))


@app.get("/test", include_in_schema=False)
async def serve_test_ui():
    return FileResponse(os.path.join(_static_dir, "test.html"))


# ── API routes ────────────────────────────────────────────────────────────────

app.include_router(router,      prefix="/api/v1")
app.include_router(test_router, prefix="/api/v1")
