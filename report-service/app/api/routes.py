import os
from fastapi import APIRouter, Query
from fastapi.responses import HTMLResponse, PlainTextResponse, FileResponse, JSONResponse
from app.generator.report_builder import render_html, render_markdown, save_report
from app.core.config import REPORTS_DIR

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok", "service": "report-service"}


@router.get("/report/preview", response_class=HTMLResponse)
async def preview(hours: float = Query(default=2, ge=0.5, le=72)):
    """Xem trước báo cáo ngay trong browser."""
    html = await render_html(hours)
    return HTMLResponse(content=html)


@router.get("/report/download/html")
async def download_html(hours: float = Query(default=2, ge=0.5, le=72)):
    """Tải xuống file HTML."""
    html = await render_html(hours)
    return HTMLResponse(
        content=html,
        headers={"Content-Disposition": "attachment; filename=traffic_report.html"},
    )


@router.get("/report/download/markdown", response_class=PlainTextResponse)
async def download_markdown(hours: float = Query(default=2, ge=0.5, le=72)):
    """Tải xuống file Markdown."""
    md = await render_markdown(hours)
    return PlainTextResponse(
        content=md,
        headers={"Content-Disposition": "attachment; filename=traffic_report.md"},
        media_type="text/markdown",
    )


@router.post("/report/save")
async def save(hours: float = Query(default=2, ge=0.5, le=72)):
    """Lưu báo cáo vào thư mục reports/ và trả về link."""
    info = await save_report(hours)
    return JSONResponse(info)


@router.get("/report/history")
async def list_reports():
    """Liệt kê các báo cáo đã lưu."""
    files = sorted(
        [f for f in os.listdir(REPORTS_DIR) if f.startswith("report_")],
        reverse=True,
    )
    return JSONResponse({
        "count": len(files),
        "files": [
            {"name": f, "url": f"/api/v1/report/file/{f}"}
            for f in files
        ]
    })


@router.get("/report/file/{filename}")
async def get_file(filename: str):
    """Mở file báo cáo đã lưu."""
    path = os.path.join(REPORTS_DIR, filename)
    if not os.path.exists(path):
        return JSONResponse({"error": "Không tìm thấy file"}, status_code=404)
    media = "text/html" if filename.endswith(".html") else "text/markdown"
    return FileResponse(path, media_type=media)
