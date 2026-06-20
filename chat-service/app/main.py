import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.api.routes import router
from app.db.connection import init_database, close_database
from app.core.config import settings

_SERVICE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="Chat Service", description="AI chatbot giám sát giao thông", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    print("[chat-service] Khoi dong...")
    print(f"[chat-service] Model: {settings.LLM_MODEL}")
    print(f"[chat-service] CV Service: {settings.CV_SERVICE_URL}")
    await init_database()
    if not settings.ANTHROPIC_API_KEY or settings.ANTHROPIC_API_KEY == "your-key-here":
        print("[chat-service] CANH BAO: ANTHROPIC_API_KEY chua duoc dat!")
    else:
        print("[chat-service] Anthropic API key OK")


@app.on_event("shutdown")
async def shutdown():
    await close_database()


_static = os.path.join(_SERVICE_DIR, "static")
if os.path.isdir(_static):
    app.mount("/static", StaticFiles(directory=_static), name="static")


@app.get("/ui", include_in_schema=False)
async def ui():
    return FileResponse(os.path.join(_static, "index.html"))


app.include_router(router, prefix="/api/v1")
