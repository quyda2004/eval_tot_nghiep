import asyncio
from datetime import datetime, timezone
from app.db.connection import get_db
from app.core.config import get_threshold_for_road


def _compute_density(road_name: str, count_car: int, count_motor: int) -> str:
    total = count_car + count_motor
    t = get_threshold_for_road(road_name)
    if total < t["v"]:
        return "vắng"
    if total < t["c1"]:
        return "bình thường"
    if total < t["c2"]:
        return "đông"
    return "rất đông"


async def snapshot_logger_loop(shared_data, names: list, interval: int = 30):
    """Mỗi `interval` giây đẩy snapshot tất cả đường vào MongoDB collection 'cv_snapshots'."""
    db = get_db()
    if db is None:
        print("[cv-service] Snapshot logger tat — MongoDB khong co.")
        return

    collection = db["cv_snapshots"]
    await collection.create_index([("road_name", 1), ("timestamp", -1)])
    print(f"[cv-service] Snapshot logger khoi dong — ghi vao 'cv_snapshots' moi {interval}s.")

    while True:
        await asyncio.sleep(interval)
        docs = []
        for name in names:
            try:
                road_data = shared_data.get(name)
                if road_data is None:
                    continue
                info = dict(road_data.get("info", {}))
                count_car   = int(info.get("count_car",   0) or 0)
                count_motor = int(info.get("count_motor", 0) or 0)
                docs.append({
                    "road_name":       name,
                    "timestamp":       datetime.now(timezone.utc),
                    "count_car":       count_car,
                    "count_motor":     count_motor,
                    "speed_car":       float(info.get("speed_car",       0) or 0),
                    "speed_motor":     float(info.get("speed_motor",     0) or 0),
                    "density":         _compute_density(name, count_car, count_motor),
                    "count_violation": int(info.get("count_violation",   0) or 0),
                    "count_red_light": int(info.get("count_red_light",   0) or 0),
                    "count_no_helmet": int(info.get("count_no_helmet",   0) or 0),
                    "count_wrong_way": int(info.get("count_wrong_way",   0) or 0),
                    "plate_numbers":   list(info.get("plate_numbers",   []) or []),
                })
            except Exception as e:
                print(f"[cv-service] Loi doc data {name}: {e}")

        if docs:
            try:
                await collection.insert_many(docs)
                print(f"[cv-service] Da ghi {len(docs)} snapshot vao MongoDB.")
            except Exception as e:
                print(f"[cv-service] Loi ghi MongoDB: {e}")
