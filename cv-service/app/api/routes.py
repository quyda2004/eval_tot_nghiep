import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from app.api import state
from app.utils.frame_utils import enrich_info_with_thresholds
from app.db.connection import is_connected, get_db
from app.core.config import MODEL_PATH, HELMET_MODEL_PATH, settings

router = APIRouter()


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health")
async def health():
    roads = state.analyzer.names if state.analyzer else []
    return {
        "status": "ok",
        "service": "cv-service",
        "roads": roads,
        "mongodb": "connected" if is_connected() else "disconnected",
        "models": {
            "detection": MODEL_PATH,
            "helmet": HELMET_MODEL_PATH or "khong co",
        },
    }


# ── Roads ─────────────────────────────────────────────────────────────────────

@router.get("/roads")
async def get_roads():
    if state.analyzer is None:
        return JSONResponse({"roads": []})
    return JSONResponse({"roads": state.analyzer.names})


@router.get("/roads/{road_name}/info")
async def get_road_info(road_name: str):
    if state.analyzer is None:
        return JSONResponse({"error": "Analyzer chua khoi tao"}, status_code=503)
    data = await asyncio.to_thread(state.analyzer.get_info_road, road_name)
    if not data:
        return JSONResponse({"error": f"Khong co du lieu cho '{road_name}'"}, status_code=404)
    return JSONResponse(enrich_info_with_thresholds(data, road_name))


@router.get("/roads/{road_name}/frame")
async def get_road_frame(road_name: str):
    if state.analyzer is None:
        return JSONResponse({"error": "Analyzer chua khoi tao"}, status_code=503)
    frame_bytes = await asyncio.to_thread(state.analyzer.get_frame_road, road_name)
    if not frame_bytes:
        return JSONResponse({"error": "Chua co frame"}, status_code=404)
    return Response(content=frame_bytes, media_type="image/jpeg")


@router.get("/roads/{road_name}/violations")
async def get_road_violations(road_name: str):
    if state.analyzer is None:
        return JSONResponse({"error": "Analyzer chua khoi tao"}, status_code=503)
    info = await asyncio.to_thread(state.analyzer.get_info_road, road_name)
    from app.core.config import get_speed_limit
    sl = get_speed_limit(road_name)
    return JSONResponse({
        "road_name":       road_name,
        "vuot_toc_do":     info.get("count_violation", 0),
        "vuot_den_do":     info.get("count_red_light", 0),
        "khong_mu":        info.get("count_no_helmet", 0),
        "speed_limit_car":   sl["car"],
        "speed_limit_motor": sl["motor"],
    })


# ── Snapshots từ MongoDB ──────────────────────────────────────────────────────

@router.get("/snapshots")
async def get_snapshots(road_name: str = None, limit: int = 50):
    db = get_db()
    if db is None:
        return JSONResponse({"error": "MongoDB khong co"}, status_code=503)
    query = {"road_name": road_name} if road_name else {}
    cursor = db["cv_snapshots"].find(query, {"_id": 0}).sort("timestamp", -1).limit(limit)
    docs = []
    async for doc in cursor:
        doc["timestamp"] = doc["timestamp"].isoformat()
        docs.append(doc)
    return JSONResponse({"count": len(docs), "data": docs})


# ── WebSocket: frames ─────────────────────────────────────────────────────────

@router.websocket("/ws/{road_name}/frames")
async def ws_frames(websocket: WebSocket, road_name: str):
    await websocket.accept()
    if state.analyzer is None:
        await websocket.send_json({"error": "Analyzer chua khoi tao"})
        await websocket.close()
        return
    try:
        while True:
            frame_bytes = await asyncio.to_thread(state.analyzer.get_frame_road, road_name)
            if frame_bytes:
                await websocket.send_bytes(frame_bytes)
            await asyncio.sleep(1 / 15)   # 15 FPS
    except WebSocketDisconnect:
        pass
    except Exception:
        await websocket.close()


# ── WebSocket: info ───────────────────────────────────────────────────────────

@router.websocket("/ws/{road_name}/info")
async def ws_info(websocket: WebSocket, road_name: str):
    await websocket.accept()
    if state.analyzer is None:
        await websocket.send_json({"error": "Analyzer chua khoi tao"})
        await websocket.close()
        return
    try:
        while True:
            data = await asyncio.to_thread(state.analyzer.get_info_road, road_name)
            await websocket.send_json(enrich_info_with_thresholds(data, road_name))
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass
    except Exception:
        await websocket.close()
