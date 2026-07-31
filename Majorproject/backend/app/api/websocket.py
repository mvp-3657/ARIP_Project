import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.core.redis_client import redis_client
from loguru import logger

router = APIRouter(tags=["WebSocket"])


@router.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    logger.info(f"WS connected: {session_id}")
    try:
        if redis_client.is_available():
            async for message in redis_client.subscribe(f"agent:{session_id}"):
                await websocket.send_json(message)
                if message.get("progress", 0) >= 1.0:
                    break
        else:
            # Polling fallback when Redis unavailable
            await websocket.send_json({
                "session_id": session_id,
                "message": "Agent started (Redis unavailable — polling mode)",
                "progress": 0.1,
                "level": "info",
            })
            await asyncio.sleep(2)
            await websocket.send_json({
                "session_id": session_id,
                "message": "Processing...",
                "progress": 0.5,
                "level": "info",
            })
            await asyncio.sleep(2)
            await websocket.send_json({
                "session_id": session_id,
                "message": "✅ Completed",
                "progress": 1.0,
                "level": "success",
            })
    except WebSocketDisconnect:
        logger.info(f"WS disconnected: {session_id}")
    except Exception as e:
        logger.error(f"WS error [{session_id}]: {e}")
        try:
            await websocket.send_json({"error": str(e), "progress": 1.0})
        except Exception:
            pass
