"""Lấy dữ liệu từ cv-service (realtime) và MongoDB (lịch sử) để build report."""
import httpx
from datetime import datetime, timezone, timedelta
from urllib.parse import quote
from app.core.config import settings
from app.db.connection import get_db

CV = settings.CV_SERVICE_URL
ROADS = ["Đường Láng", "Ngã Tư Sở", "Nguyễn Trãi", "Văn Quán", "Văn Phú"]


async def fetch_realtime() -> dict:
    """Lấy data realtime 5 đường từ cv-service."""
    results = {}
    async with httpx.AsyncClient(timeout=5) as client:
        for road in ROADS:
            try:
                r = await client.get(f"{CV}/api/v1/roads/{quote(road)}/info")
                results[road] = r.json() if r.status_code == 200 else {"error": f"HTTP {r.status_code}"}
            except Exception as e:
                results[road] = {"error": str(e)}
    return results


async def fetch_history(hours_ago: float = 2) -> dict:
    """Aggregate lịch sử từ cv_snapshots trong N giờ."""
    db = get_db()
    if db is None:
        return {}
    since = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    pipeline = [
        {"$match": {"timestamp": {"$gte": since}}},
        {"$group": {
            "_id": "$road_name",
            "avg_car":         {"$avg": "$count_car"},
            "avg_motor":       {"$avg": "$count_motor"},
            "avg_speed_car":   {"$avg": "$speed_car"},
            "avg_speed_motor": {"$avg": "$speed_motor"},
            "max_total":       {"$max": {"$add": ["$count_car", "$count_motor"]}},
            "total_violation": {"$sum": "$count_violation"},
            "total_red_light": {"$sum": "$count_red_light"},
            "total_no_helmet": {"$sum": "$count_no_helmet"},
            "records":         {"$sum": 1},
        }},
    ]
    results = {}
    async for doc in db["cv_snapshots"].aggregate(pipeline):
        results[doc["_id"]] = {
            "avg_car":         round(doc.get("avg_car") or 0, 1),
            "avg_motor":       round(doc.get("avg_motor") or 0, 1),
            "avg_speed_car":   round(doc.get("avg_speed_car") or 0, 1),
            "avg_speed_motor": round(doc.get("avg_speed_motor") or 0, 1),
            "max_total":       int(doc.get("max_total") or 0),
            "total_violation": int(doc.get("total_violation") or 0),
            "total_red_light": int(doc.get("total_red_light") or 0),
            "total_no_helmet": int(doc.get("total_no_helmet") or 0),
            "records":         doc.get("records", 0),
        }
    return results


async def fetch_timeline(road_name: str, hours_ago: float = 2, points: int = 20) -> list:
    """Lấy timeline data của 1 đường để vẽ chart xu hướng."""
    db = get_db()
    if db is None:
        return []
    since = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    cursor = db["cv_snapshots"].find(
        {"road_name": road_name, "timestamp": {"$gte": since}},
        {"_id": 0, "timestamp": 1, "count_car": 1, "count_motor": 1}
    ).sort("timestamp", 1).limit(points)
    rows = []
    async for doc in cursor:
        rows.append({
            "time":  doc["timestamp"].strftime("%H:%M"),
            "car":   doc.get("count_car", 0),
            "motor": doc.get("count_motor", 0),
        })
    return rows
