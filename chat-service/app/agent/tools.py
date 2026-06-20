"""
7 tools gọi cv-service (realtime) + MongoDB (lịch sử).
Tất cả là sync (chạy trong to_thread) để đơn giản + tương thích MCP pattern.
"""
import json
import pymongo
from urllib.parse import quote
import httpx
from app.core.config import settings

CV = settings.CV_SERVICE_URL

# ── MongoDB sync client (dùng trong thread) ───────────────────────────────────

_mongo_client: pymongo.MongoClient = None

def _get_db():
    global _mongo_client
    if _mongo_client is None:
        _mongo_client = pymongo.MongoClient(
            settings.MONGODB_URL, serverSelectionTimeoutMS=3000
        )
    return _mongo_client.get_default_database()

def _label(d: str) -> str:
    return {"v": "Thông thoáng", "c1": "Đông đúc nhẹ", "c2": "Đông đúc", "tac": "Tắc nghẽn"}.get(d, d or "—")


# ── Tools ─────────────────────────────────────────────────────────────────────

def list_roads() -> str:
    """Lấy danh sách tất cả tuyến đường đang giám sát."""
    try:
        r = httpx.get(f"{CV}/api/v1/roads", timeout=5)
        return r.text
    except Exception as e:
        return json.dumps({"error": str(e), "roads": []}, ensure_ascii=False)


def get_realtime_info(road_name: str) -> str:
    """Lấy thông tin giao thông thời gian thực: số xe, tốc độ, mức độ tắc nghẽn, vi phạm.
    Tên đường hợp lệ: Đường Láng, Ngã Tư Sở, Nguyễn Trãi, Văn Quán, Văn Phú."""
    try:
        r = httpx.get(f"{CV}/api/v1/roads/{quote(road_name)}/info", timeout=5)
        return r.text
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def get_realtime_frame(road_name: str) -> str:
    """Lấy URL ảnh camera thời gian thực của tuyến đường để hiển thị trực quan.
    Chỉ gọi khi user yêu cầu xem ảnh hoặc cần quan sát trực tiếp."""
    return json.dumps({
        "road_name": road_name,
        "frame_url": f"{CV}/api/v1/roads/{quote(road_name)}/frame",
        "note": "URL này trả về JPEG trực tiếp, có thể embed vào <img>",
    }, ensure_ascii=False)


def get_all_roads_summary() -> str:
    """Lấy tổng quan tất cả 5 tuyến đường cùng lúc — dùng khi hỏi so sánh hoặc toàn hệ thống."""
    roads = ["Đường Láng", "Ngã Tư Sở", "Nguyễn Trãi", "Văn Quán", "Văn Phú"]
    results = {}
    for name in roads:
        try:
            r = httpx.get(f"{CV}/api/v1/roads/{quote(name)}/info", timeout=5)
            data = r.json()
            results[name] = {
                "count_car":       data.get("count_car", 0),
                "count_motor":     data.get("count_motor", 0),
                "speed_car":       data.get("speed_car", 0),
                "speed_motor":     data.get("speed_motor", 0),
                "density_status":  data.get("density_status", "—"),
                "count_violation": data.get("count_violation", 0),
            }
        except Exception as e:
            results[name] = {"error": str(e)}
    return json.dumps(results, ensure_ascii=False)


def get_violations_road(road_name: str) -> str:
    """Lấy số vi phạm hiện tại (vượt tốc độ, vượt đèn đỏ, không đội mũ) của một tuyến đường."""
    try:
        r = httpx.get(f"{CV}/api/v1/roads/{quote(road_name)}/violations", timeout=5)
        return r.text
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def query_traffic_history(road_name: str = "", hours_ago: float = 1) -> str:
    """Tra cứu lịch sử mật độ và tốc độ xe từ database trong N giờ qua.
    Để road_name trống = tất cả đường. hours_ago mặc định 1."""
    from datetime import datetime, timezone, timedelta
    try:
        col = _get_db()["cv_snapshots"]
        since = datetime.now(timezone.utc) - timedelta(hours=float(hours_ago or 1))
        match = {"timestamp": {"$gte": since}}
        if road_name:
            match["road_name"] = road_name
        pipeline = [
            {"$match": match},
            {"$group": {
                "_id": "$road_name",
                "avg_car":         {"$avg": "$count_car"},
                "avg_motor":       {"$avg": "$count_motor"},
                "avg_speed_car":   {"$avg": "$speed_car"},
                "avg_speed_motor": {"$avg": "$speed_motor"},
                "max_total":       {"$max": {"$add": ["$count_car", "$count_motor"]}},
                "records":         {"$sum": 1},
            }},
            {"$sort": {"_id": 1}},
        ]
        results = []
        for doc in col.aggregate(pipeline):
            results.append({
                "road_name":       doc["_id"],
                "avg_car":         round(doc.get("avg_car") or 0, 1),
                "avg_motor":       round(doc.get("avg_motor") or 0, 1),
                "avg_speed_car":   round(doc.get("avg_speed_car") or 0, 1),
                "avg_speed_motor": round(doc.get("avg_speed_motor") or 0, 1),
                "max_total":       int(doc.get("max_total") or 0),
                "records":         doc.get("records", 0),
            })
        return json.dumps({
            "period_hours": hours_ago,
            "results": results,
            "note": f"Tổng hợp {len(results)} tuyến trong {hours_ago}h qua từ cv_snapshots",
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def generate_report(hours: float = 2) -> str:
    """Tạo và lưu báo cáo giao thông (HTML + Markdown) vào report-service.
    Chỉ gọi khi user yêu cầu rõ ràng: 'tạo báo cáo', 'xuất báo cáo', 'lập báo cáo'."""
    try:
        r = httpx.post(
            f"{settings.REPORT_SERVICE_URL}/api/v1/report/save",
            params={"hours": hours},
            timeout=30,
        )
        data = r.json()
        return json.dumps({
            "success": True,
            "message": f"Báo cáo đã được tạo thành công cho {hours}h gần nhất",
            "html_url": f"{settings.REPORT_SERVICE_URL}{data.get('html_url', '')}",
            "md_url":   f"{settings.REPORT_SERVICE_URL}{data.get('md_url', '')}",
            "preview_url": f"{settings.REPORT_SERVICE_URL}/ui",
            "timestamp": data.get("timestamp", ""),
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def get_violation_ranking(hours_ago: float = 24) -> str:
    """Xếp hạng tuyến đường vi phạm nhiều nhất trong N giờ qua (mặc định 24h).
    Bao gồm: vượt tốc độ, vượt đèn đỏ, không đội mũ bảo hiểm."""
    from datetime import datetime, timezone, timedelta
    try:
        col = _get_db()["cv_snapshots"]
        since = datetime.now(timezone.utc) - timedelta(hours=float(hours_ago or 24))
        pipeline = [
            {"$match": {"timestamp": {"$gte": since}}},
            {"$group": {
                "_id":             "$road_name",
                "vuot_toc":        {"$sum": "$count_violation"},
                "vuot_den":        {"$sum": "$count_red_light"},
                "khong_mu":        {"$sum": "$count_no_helmet"},
                "records":         {"$sum": 1},
            }},
            {"$addFields": {"tong": {"$add": ["$vuot_toc", "$vuot_den", "$khong_mu"]}}},
            {"$sort": {"tong": -1}},
        ]
        results = []
        for doc in col.aggregate(pipeline):
            results.append({
                "road_name":   doc["_id"],
                "vuot_toc_do": doc["vuot_toc"],
                "vuot_den_do": doc["vuot_den"],
                "khong_mu":    doc["khong_mu"],
                "tong":        doc["tong"],
                "records":     doc["records"],
            })
        return json.dumps({"period_hours": hours_ago, "ranking": results}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOL_FN_MAP = {
    "list_roads":            list_roads,
    "get_realtime_info":     get_realtime_info,
    "get_realtime_frame":    get_realtime_frame,
    "get_all_roads_summary": get_all_roads_summary,
    "get_violations_road":   get_violations_road,
    "query_traffic_history": query_traffic_history,
    "get_violation_ranking": get_violation_ranking,
    "generate_report":       generate_report,
}

TOOLS_SCHEMA = [
    {
        "name": "list_roads",
        "description": "Lấy danh sách tất cả tuyến đường đang được giám sát",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_realtime_info",
        "description": "Lấy thông tin giao thông thời gian thực của một tuyến: số xe ô tô, xe máy, tốc độ trung bình, mức độ tắc nghẽn, số vi phạm trong chu kỳ hiện tại",
        "input_schema": {
            "type": "object",
            "properties": {
                "road_name": {"type": "string", "description": "Tên tuyến đường, ví dụ: 'Đường Láng'"}
            },
            "required": ["road_name"],
        },
    },
    {
        "name": "get_realtime_frame",
        "description": "Lấy URL ảnh camera thời gian thực của tuyến đường. Chỉ gọi khi user hỏi xem ảnh hoặc cần quan sát trực tiếp camera",
        "input_schema": {
            "type": "object",
            "properties": {
                "road_name": {"type": "string", "description": "Tên tuyến đường"}
            },
            "required": ["road_name"],
        },
    },
    {
        "name": "get_all_roads_summary",
        "description": "Lấy tổng quan tất cả 5 tuyến đường cùng lúc. Dùng khi hỏi so sánh, đường nào đông nhất, tổng quan toàn hệ thống",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_violations_road",
        "description": "Lấy số vi phạm giao thông hiện tại của một tuyến: vượt tốc độ, vượt đèn đỏ, không đội mũ bảo hiểm",
        "input_schema": {
            "type": "object",
            "properties": {
                "road_name": {"type": "string", "description": "Tên tuyến đường"}
            },
            "required": ["road_name"],
        },
    },
    {
        "name": "query_traffic_history",
        "description": "Tra cứu lịch sử mật độ và tốc độ xe từ database. Dùng để phân tích xu hướng, giờ cao điểm, so sánh theo thời gian",
        "input_schema": {
            "type": "object",
            "properties": {
                "road_name": {"type": "string", "description": "Tên tuyến đường (để trống = tất cả)"},
                "hours_ago": {"type": "number", "description": "Số giờ cần tra cứu, mặc định 1"},
            },
            "required": [],
        },
    },
    {
        "name": "get_violation_ranking",
        "description": "Xếp hạng tuyến đường vi phạm nhiều nhất trong N giờ qua. Dùng khi hỏi đường nào nguy hiểm nhất, tổng hợp vi phạm",
        "input_schema": {
            "type": "object",
            "properties": {
                "hours_ago": {"type": "number", "description": "Số giờ thống kê, mặc định 24"}
            },
            "required": [],
        },
    },
    {
        "name": "generate_report",
        "description": "Tạo và lưu báo cáo giao thông đầy đủ (HTML + Markdown) bao gồm biểu đồ, bảng thống kê, xếp hạng vi phạm. CHỈ gọi khi user CHÍNH XÁC yêu cầu tạo báo cáo, xuất báo cáo, lập báo cáo — không tự động gọi",
        "input_schema": {
            "type": "object",
            "properties": {
                "hours": {"type": "number", "description": "Kỳ phân tích tính từ hiện tại (giờ), mặc định 2. Ví dụ: 1, 2, 6, 12, 24"}
            },
            "required": [],
        },
    },
]


def execute_tool(name: str, inputs: dict) -> str:
    fn = TOOL_FN_MAP.get(name)
    if fn is None:
        return json.dumps({"error": f"Tool '{name}' không tồn tại"}, ensure_ascii=False)
    try:
        return fn(**{k: v for k, v in inputs.items() if v is not None})
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
