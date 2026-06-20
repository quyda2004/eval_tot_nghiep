import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from app.agent.chatbot import run_agent, clear_history, get_history
from app.db.connection import is_connected

router = APIRouter()


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "chat-service",
        "mongodb": "connected" if is_connected() else "disconnected",
    }


@router.websocket("/ws/chat/{session_id}")
async def ws_chat(websocket: WebSocket, session_id: str):
    """
    WebSocket chat — stream từng event về client:
      → tool_start, tool_result, text_delta, done, error
    Client gửi: {"message": "..."}
    """
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
                user_msg = data.get("message", "").strip()
            except Exception:
                user_msg = raw.strip()

            if not user_msg:
                continue

            async for event in run_agent(session_id, user_msg):
                await websocket.send_text(json.dumps(event, ensure_ascii=False))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
        except Exception:
            pass


@router.delete("/chat/history/{session_id}")
async def delete_history(session_id: str):
    clear_history(session_id)
    return JSONResponse({"status": "ok", "session_id": session_id})


@router.get("/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    history = get_history(session_id)
    return JSONResponse({"session_id": session_id, "count": len(history), "messages": history})
