"""Build report dict từ raw data, rồi render ra HTML + Markdown."""
import os
from datetime import datetime, timezone
from jinja2 import Environment, FileSystemLoader
from app.core.config import TEMPLATES_DIR, REPORTS_DIR
from app.generator.data_fetcher import fetch_realtime, fetch_history, fetch_timeline, ROADS

_DENSITY_LABEL = {
    "v":   ("Thông thoáng", "#22c55e"),
    "c1":  ("Đông đúc nhẹ", "#eab308"),
    "c2":  ("Đông đúc",     "#f97316"),
    "tac": ("Tắc nghẽn",    "#ef4444"),
}

jinja = Environment(loader=FileSystemLoader(TEMPLATES_DIR), autoescape=True)


async def build_report(hours: float = 2) -> dict:
    now_vn = datetime.now()
    realtime = await fetch_realtime()
    history  = await fetch_history(hours)
    # Timeline cho đường đông nhất (dùng làm chart đại diện)
    timelines = {}
    for road in ROADS:
        timelines[road] = await fetch_timeline(road, hours)

    rows = []
    total_car = total_motor = total_viol = total_red = total_helmet = 0

    for road in ROADS:
        rt  = realtime.get(road, {})
        hist = history.get(road, {})
        density = rt.get("density", "v")
        label, color = _DENSITY_LABEL.get(density, ("—", "#64748b"))
        car   = rt.get("count_car",   0) or 0
        motor = rt.get("count_motor", 0) or 0
        viol  = hist.get("total_violation", 0)
        red   = hist.get("total_red_light", 0)
        helm  = hist.get("total_no_helmet", 0)
        rows.append({
            "road":          road,
            "count_car":     car,
            "count_motor":   motor,
            "count_total":   car + motor,
            "speed_car":     rt.get("speed_car",   0) or 0,
            "speed_motor":   rt.get("speed_motor", 0) or 0,
            "density_label": label,
            "density_color": color,
            "avg_car":       hist.get("avg_car", "—"),
            "avg_motor":     hist.get("avg_motor", "—"),
            "total_violation": viol,
            "total_red_light": red,
            "total_no_helmet": helm,
            "total_all_viol":  viol + red + helm,
            "records":         hist.get("records", 0),
        })
        total_car   += car
        total_motor += motor
        total_viol  += viol
        total_red   += red
        total_helmet+= helm

    rows_sorted_density = sorted(rows, key=lambda r: r["count_total"], reverse=True)

    return {
        "generated_at":   now_vn.strftime("%d/%m/%Y %H:%M:%S"),
        "period_hours":   hours,
        "roads":          rows,
        "roads_sorted":   rows_sorted_density,
        "total_car":      total_car,
        "total_motor":    total_motor,
        "total_vehicles": total_car + total_motor,
        "total_violation":total_viol,
        "total_red_light":total_red,
        "total_no_helmet":total_helmet,
        "total_all_viol": total_viol + total_red + total_helmet,
        "timelines":      timelines,
        "has_db_data":    bool(history),
        "cv_service_url": "http://localhost:8007",
    }


async def render_html(hours: float = 2) -> str:
    data = await build_report(hours)
    tmpl = jinja.get_template("report.html")
    return tmpl.render(**data)


async def render_markdown(hours: float = 2) -> str:
    data = await build_report(hours)
    now  = data["generated_at"]
    h    = data["period_hours"]
    lines = [
        f"# Báo Cáo Giao Thông Hà Nội",
        f"",
        f"> **Thời gian:** {now}  ",
        f"> **Kỳ phân tích:** {h} giờ gần nhất",
        f"",
        f"---",
        f"",
        f"## Tổng Quan",
        f"",
        f"| Chỉ số | Giá trị |",
        f"|--------|---------|",
        f"| Tổng xe (realtime) | **{data['total_vehicles']}** xe |",
        f"| Ô tô | {data['total_car']} xe |",
        f"| Xe máy | {data['total_motor']} xe |",
        f"| Vi phạm tốc độ ({h}h) | {data['total_violation']} |",
        f"| Vượt đèn đỏ ({h}h) | {data['total_red_light']} |",
        f"| Không đội mũ ({h}h) | {data['total_no_helmet']} |",
        f"",
        f"---",
        f"",
        f"## Mật Độ Giao Thông (Thời Gian Thực)",
        f"",
        f"| Tuyến đường | Ô tô | Xe máy | Tổng | Tốc độ TB | Trạng thái |",
        f"|-------------|------|--------|------|-----------|------------|",
    ]
    for r in data["roads"]:
        avg_spd = round((r["speed_car"] + r["speed_motor"]) / 2, 1) if (r["speed_car"] or r["speed_motor"]) else 0
        lines.append(
            f"| {r['road']} | {r['count_car']} | {r['count_motor']} | **{r['count_total']}** | {avg_spd} km/h | {r['density_label']} |"
        )

    lines += [
        f"",
        f"---",
        f"",
        f"## Vi Phạm Giao Thông ({h} Giờ Qua)",
        f"",
        f"| Tuyến đường | Vượt tốc độ | Vượt đèn đỏ | Không đội mũ | Tổng |",
        f"|-------------|------------|-------------|-------------|------|",
    ]
    for r in sorted(data["roads"], key=lambda x: x["total_all_viol"], reverse=True):
        lines.append(
            f"| {r['road']} | {r['total_violation']} | {r['total_red_light']} | {r['total_no_helmet']} | **{r['total_all_viol']}** |"
        )

    lines += [
        f"",
        f"---",
        f"",
        f"*Báo cáo được tạo tự động bởi Report Service — Hệ thống giám sát giao thông thông minh*",
    ]
    return "\n".join(lines)


async def save_report(hours: float = 2) -> dict:
    """Render + lưu cả HTML và MD ra thư mục reports/."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_content = await render_html(hours)
    md_content   = await render_markdown(hours)

    html_path = os.path.join(REPORTS_DIR, f"report_{ts}.html")
    md_path   = os.path.join(REPORTS_DIR, f"report_{ts}.md")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    return {
        "timestamp": ts,
        "html_file": f"report_{ts}.html",
        "md_file":   f"report_{ts}.md",
        "html_url":  f"/api/v1/report/file/report_{ts}.html",
        "md_url":    f"/api/v1/report/file/report_{ts}.md",
    }
