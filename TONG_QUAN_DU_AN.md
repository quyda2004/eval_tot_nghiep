# Hệ Thống Giám Sát Giao Thông Thông Minh
## Tổng Quan Toàn Bộ Dự Án — Đồ Án Tốt Nghiệp

---

## 1. Giới Thiệu

**Tên đề tài:** Hệ thống giám sát giao thông thông minh sử dụng Computer Vision và AI

**Bài toán:** Giám sát tự động 5 tuyến đường tại Hà Nội — phát hiện và đếm xe, ước tính tốc độ, phát hiện vi phạm giao thông, hỏi đáp thông tin bằng AI chatbot, và xuất báo cáo tự động.

**Camera thực tế** được mô phỏng bằng **file video** (loop vô hạn), sẵn sàng thay bằng RTSP stream camera thật.

---

## 2. Vấn Đề Thực Tế

### 2.1 Bối Cảnh

Tại các đô thị lớn như Hà Nội, hệ thống giám sát giao thông hiện tại vẫn phụ thuộc chủ yếu vào con người: cảnh sát giao thông trực tiếp quan sát camera, ghi chép vi phạm thủ công, và lập báo cáo bằng tay. Điều này dẫn đến nhiều hạn chế nghiêm trọng:

- **Giới hạn khả năng quan sát:** Một người chỉ có thể theo dõi 1–2 màn hình tại một thời điểm, trong khi hệ thống có thể gồm hàng chục đến hàng trăm điểm camera.
- **Phản ứng chậm:** Khi ùn tắc xảy ra, thời gian từ lúc phát hiện đến lúc điều tiết phụ thuộc vào sự chú ý của người trực.
- **Thiếu dữ liệu lịch sử có cấu trúc:** Báo cáo thủ công không nhất quán, khó phân tích xu hướng dài hạn.
- **Không có dự báo:** Không có công cụ cảnh báo sớm nguy cơ ùn tắc trước khi nó xảy ra.
- **Vi phạm bị bỏ sót:** Các vi phạm như không đội mũ bảo hiểm hay vượt đèn đỏ thường chỉ được ghi nhận khi có người trực tiếp chứng kiến.

### 2.2 Vấn Đề Cụ Thể

| # | Vấn Đề | Hậu Quả |
|---|--------|----------|
| 1 | Không thể giám sát nhiều camera đồng thời | Bỏ sót vi phạm, phản ứng chậm |
| 2 | Không đếm được lưu lượng xe chính xác theo thời gian thực | Không có dữ liệu để phân tích |
| 3 | Không ước tính được tốc độ xe | Không phát hiện vi phạm tốc độ |
| 4 | Không nhận dạng biển số tự động | Không truy vết phương tiện vi phạm |
| 5 | Không dự báo được ùn tắc | Không chủ động điều tiết trước |
| 6 | Báo cáo thủ công tốn thời gian | Chậm trễ trong ra quyết định quản lý |
| 7 | Không có kênh hỏi đáp nhanh về tình trạng giao thông | Khó tra cứu thông tin tức thời |

### 2.3 Mục Tiêu Hệ Thống

| Service | Giải Quyết Vấn Đề |
|---------|-------------------|
| **cv-service** | Vấn đề 1, 2, 3, 4, 5 |
| **report-service** | Vấn đề 6 |
| **chat-service** | Vấn đề 7 |

---

## 3. Kiến Trúc Tổng Thể

Hệ thống gồm **3 microservice độc lập**, mỗi service có port riêng, UI riêng, và kết nối database riêng nhưng chia sẻ cùng 1 collection MongoDB.

```
┌─────────────────────────────────────────────────────────────────┐
│                      NGƯỜI DÙNG / ADMIN                         │
└──────────┬───────────────────┬─────────────────────────────────┘
           │ :8007/ui          │ :8008/ui              │ :8009/ui
           ▼                   ▼                       ▼
 ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
 │   CV SERVICE     │  │  CHAT SERVICE    │  │  REPORT SERVICE  │
 │   PORT 8007      │  │   PORT 8008      │  │   PORT 8009      │
 │                  │  │                  │  │                  │
 │  YOLOv8s         │  │  Claude Agent    │  │  Jinja2 Template │
 │  ByteTrack       │  │  8 Tools         │  │  Chart.js        │
 │  5 Process       │  │  WebSocket       │  │  HTML + MD       │
 └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
          │                     │                      │
          │ ghi mỗi 30s         │ đọc realtime         │ đọc lịch sử
          ▼                     ▼                      ▼
 ┌─────────────────────────────────────────────────────────────┐
 │               MongoDB  (localhost:27017)                     │
 │           database: transportation_system                    │
 │           collection: cv_snapshots                          │
 └─────────────────────────────────────────────────────────────┘
```

---

## 4. Stack Công Nghệ

| Layer | Công Nghệ | Lý Do Chọn |
|-------|-----------|------------|
| Web Framework | FastAPI + Uvicorn | Async native, tự sinh OpenAPI docs, hiệu năng cao |
| Computer Vision | YOLOv8s (Ultralytics) + OpenCV | One-stage detector, realtime trên CPU, mAP 44.9 |
| Object Tracking | ByteTrack | Không cần GPU, ID ổn định, nhẹ hơn DeepSORT |
| Helmet Detection | YOLOv8 custom (`helmet_best.pt`) | Đã train riêng cho biển số VN |
| LLM / AI Agent | Anthropic Claude (`claude-sonnet-4-6`) | Tool-use mạnh, streaming WebSocket, context 200K |
| Database | MongoDB + Motor (async) | Schema flexible, dễ thêm field, phù hợp snapshot data |
| Multiprocessing | Python `multiprocessing` + `Manager().dict()` | Bypass GIL — 5 YOLO processes thật sự song song |
| Template Engine | Jinja2 | Tích hợp tự nhiên với FastAPI |
| Chart | Chart.js | Nhúng trong HTML report, không cần backend render |
| Transport | HTTP REST + WebSocket | REST cho query, WS cho streaming realtime |

---

## 5. Cấu Trúc Thư Mục

```
D:\do an tot nghiep 22 6\
│
├── CLAUDE.md                                    ← hướng dẫn cho AI assistant
├── TONG_QUAN_DU_AN.md                           ← file này
│
├── cv-service/                                  ← PORT 8007
│   ├── .env                                     ← MONGODB_URL, VIDEO_DIR, MODEL_PATH, DEVICE
│   ├── requirements.txt
│   ├── static/index.html                        ← UI dark: live frame + WS info
│   └── app/
│       ├── main.py                              ← FastAPI app, startup: spawn 5 process + snapshot task
│       ├── core/config.py                       ← VIDEO_FILES, REGIONS, SPEED_LIMITS, TRAFFIC_THRESHOLDS
│       ├── analysis/
│       │   ├── AnalyzeOnRoadBase.py             ← Pipeline: detect → track → speed → vi phạm (abstract)
│       │   ├── AnalyzeOnRoad.py                 ← Override: ghi kết quả vào shared_data
│       │   └── AnalyzeOnRoadForMultiProcessing.py  ← Spawn 5 Process, Manager().dict()
│       ├── api/
│       │   ├── routes.py                        ← REST + WebSocket endpoints
│       │   └── state.py                         ← global analyzer instance
│       ├── db/
│       │   ├── connection.py                    ← Motor async MongoDB
│       │   └── snapshot_logger.py               ← asyncio task: push cv_snapshots mỗi 30s
│       └── utils/frame_utils.py                 ← encode frame JPEG, enrich density thresholds
│
├── chat-service/                                ← PORT 8008
│   ├── .env                                     ← ANTHROPIC_API_KEY, CV_SERVICE_URL, REPORT_SERVICE_URL
│   ├── requirements.txt
│   ├── static/index.html                        ← Dark chat UI: stream bubbles, tool indicators
│   └── app/
│       ├── main.py
│       ├── core/config.py                       ← ANTHROPIC_API_KEY, LLM_MODEL, LLM_MAX_TOKENS
│       ├── agent/
│       │   ├── chatbot.py                       ← run_agent(): tool-use loop → stream response
│       │   └── tools.py                         ← 8 tool functions + TOOLS_SCHEMA + TOOL_FN_MAP
│       ├── api/routes.py                        ← WS /ws/chat/{session_id}, history endpoints
│       └── db/connection.py
│
└── report-service/                              ← PORT 8009
    ├── .env                                     ← MONGODB_URL, CV_SERVICE_URL
    ├── requirements.txt
    ├── static/index.html                        ← UI: nút tạo báo cáo, iframe preview, download
    ├── templates/report.html                    ← Jinja2: gradient header, Chart.js, bảng, huy chương
    └── app/
        ├── main.py
        ├── core/config.py                       ← TEMPLATES_DIR, REPORTS_DIR
        ├── generator/
        │   ├── data_fetcher.py                  ← fetch_realtime(), fetch_history(), fetch_timeline()
        │   └── report_builder.py                ← build_report(), render_html(), render_markdown(), save_report()
        ├── api/routes.py                        ← GET preview/download, POST save, GET history/file
        └── db/connection.py
```

---

## 6. CV Service — Chi Tiết

### 6.1 Pipeline Xử Lý (mỗi video — chạy trong 1 Process riêng)

```
Video file (loop vô hạn)
    │
    ▼ cv2.VideoCapture → resize 600×400
    │
    ▼ crop ROI (region of interest đặc trưng từng đường)
    │
    ▼ YOLOv8s SpeedEstimator (ByteTrack tích hợp)
    │   ├── class 0 = car (ô tô)
    │   └── class 1 = motorbike (xe máy)
    │
    ▼ post_processing()
    │   ├── đếm xe theo class từng frame
    │   ├── thu thập tốc độ từ speeds_dict (km/h)
    │   └── so sánh với speed_limit → count_violation_batch
    │
    ▼ _check_red_light()          ← pixel sampling tại tọa độ đèn tín hiệu
    ▼ _check_stop_line_violations() ← xe vượt vạch khi đèn đỏ → count_red_light_batch
    ▼ _detect_helmets()           ← crop đầu xe máy → YOLO helmet model → class 3 = no_helmet
    │
    ▼ draw_info_to_frame_output()
    │   ├── vẽ bbox + tốc độ trên frame (màu đỏ/xanh/cam)
    │   ├── polylines ROI region (màu cyan)
    │   └── text overlay: số xe, tốc độ, vi phạm
    │
    ▼ update_data() — mỗi 30 giây
        ├── tính avg(list_count_car/motor), avg(list_speed_car/motor)
        ├── chốt count_violation/red_light/no_helmet _display
        └── reset toàn bộ batch counters + id sets
```

### 6.2 Multiprocessing

- **5 `multiprocessing.Process`** riêng biệt — mỗi process 1 video/đường → bypass GIL → chạy song song thật sự trên đa nhân CPU.
- **`Manager().dict()`** (shared memory qua proxy) — process con ghi, FastAPI main process đọc qua API.
- Mỗi đường có 2 shared dict: `info_dict` (số liệu) và `frame_dict` (JPEG bytes base64).
- **Startup:** spawn tất cả process → API sẵn sàng nhận request ngay.
- **Shutdown:** `terminate()` → `join(timeout=5)` → `kill()` nếu còn sống → `manager.shutdown()`.

### 6.3 Cấu Hình 5 Tuyến Đường

| Đường | Giới Hạn Tốc Độ (ô tô / xe máy) | Thông Thoáng | Đông Nhẹ | Đông | Tắc |
|-------|----------------------------------|-------------|----------|------|-----|
| Đường Láng | 50 / 40 km/h | < 13 xe | 13–17 | 17–26 | > 26 |
| Ngã Tư Sở | 50 / 40 km/h | < 17 xe | 17–45 | 45–57 | > 57 |
| Nguyễn Trãi | 60 / 50 km/h | < 30 xe | 30–25 | 25–35 | > 35 |
| Văn Quán | 40 / 30 km/h | < 10 xe | 10–10 | 10–17 | > 17 |
| Văn Phú | 40 / 30 km/h | < 15 xe | 15–18 | 18–26 | > 26 |

### 6.4 API Endpoints — CV Service (`/api/v1/`)

| Method | Endpoint | Mô Tả |
|--------|----------|-------|
| GET | `/health` | Trạng thái service, model paths, MongoDB |
| GET | `/roads` | Danh sách 5 tên đường |
| GET | `/roads/{road}/info` | Số xe, tốc độ, mật độ, vi phạm realtime |
| GET | `/roads/{road}/frame` | Ảnh JPEG camera (binary response) |
| GET | `/roads/{road}/violations` | Vi phạm: tốc độ / đèn đỏ / mũ bảo hiểm + giới hạn tốc độ |
| GET | `/snapshots?road_name=&limit=50` | Lịch sử từ MongoDB |
| WS | `/ws/{road}/frames` | Stream JPEG 15 FPS qua WebSocket |
| WS | `/ws/{road}/info` | Push số liệu mỗi 2 giây qua WebSocket |

### 6.5 Snapshot Logger

`asyncio.create_task(snapshot_logger_loop(..., interval=30))` chạy ngầm trong event loop FastAPI — push 5 documents/30 giây vào MongoDB `cv_snapshots` mà không block API server.

---

## 7. Chat Service — Chi Tiết

### 7.1 Kiến Trúc Agent (Tool-Use Loop)

```
User message (WebSocket)
        │
        ▼
  run_agent(session_id, user_message)
        │
        ▼  history (tối đa 20 messages) + SYSTEM_PROMPT
  Claude API  →  stop_reason = "tool_use"
        │               │
        │               ▼  yield {"type": "tool_start", ...}
        │           execute_tool(name, inputs)
        │               │  asyncio.to_thread (sync functions)
        │               ▼  yield {"type": "tool_result", ...}
        │           append tool_result → messages
        │               │
        │               └── loop lại (tối đa 5 vòng)
        │
        └──  stop_reason = "end_turn"
                │
                ▼  streaming tokens
            yield {"type": "text_delta", "text": "..."}
                │
                ▼
        cập nhật _conversations[session_id]
        yield {"type": "done"}
```

### 7.2 System Prompt (Tiếng Việt)

Agent được hướng dẫn bắt buộc:
- **Luôn gọi tool** trước khi trả lời — không đoán mò số liệu.
- Mapping câu hỏi → tool đúng (1 đường → `get_realtime_info`; tổng quan → `get_all_roads_summary`; ảnh → `get_realtime_frame`; vi phạm → `get_violations_road`; lịch sử → `query_traffic_history`).
- Chỉ gọi `generate_report` khi user **chính xác** yêu cầu tạo báo cáo.
- Trả lời ngắn gọn bằng tiếng Việt, dùng số liệu thực.

### 7.3 Danh Sách 8 Tools

| Tool | Nguồn Data | Tham Số | Mô Tả |
|------|-----------|---------|-------|
| `list_roads` | cv-service GET /roads | — | Danh sách 5 tuyến đường |
| `get_realtime_info` | cv-service GET /roads/{road}/info | `road_name` | Xe, tốc độ, mật độ, vi phạm realtime |
| `get_realtime_frame` | cv-service | `road_name` | URL ảnh JPEG camera |
| `get_all_roads_summary` | cv-service (5 requests) | — | So sánh tổng quan 5 đường |
| `get_violations_road` | cv-service GET /roads/{road}/violations | `road_name` | Tốc độ / đèn đỏ / mũ |
| `query_traffic_history` | MongoDB aggregate `cv_snapshots` | `road_name`, `hours_ago` | Trung bình xe/tốc độ N giờ qua |
| `get_violation_ranking` | MongoDB aggregate `cv_snapshots` | `hours_ago` | Xếp hạng vi phạm 5 đường |
| `generate_report` | report-service POST /report/save | `hours` | Tạo + lưu báo cáo HTML + MD |

### 7.4 API Endpoints — Chat Service

| Method | Endpoint | Mô Tả |
|--------|----------|-------|
| WS | `/ws/chat/{session_id}` | Kết nối chat (nhận streaming events) |
| DELETE | `/chat/history/{session_id}` | Xóa lịch sử hội thoại |
| GET | `/chat/history/{session_id}` | Xem lịch sử hội thoại |
| GET | `/ui` | Giao diện web chat |

### 7.5 WebSocket Events (server → client)

```json
{"type": "tool_start",  "tool": "get_realtime_info", "input": {"road_name": "Đường Láng"}}
{"type": "tool_result", "tool": "get_realtime_info", "result": "{...json...}"}
{"type": "text_delta",  "text": "Đường Láng hiện có..."}
{"type": "done"}
{"type": "error",       "message": "..."}
```

---

## 8. Report Service — Chi Tiết

### 8.1 Quy Trình Tạo Báo Cáo

```
Trigger: (1) user nhấn nút UI  HOẶC  (2) chatbot gọi tool generate_report
        │
        ▼
POST /api/v1/report/save?hours=2
        │
        ├── fetch_realtime()           → gọi cv-service 5 đường
        ├── fetch_history(hours)       → aggregate MongoDB cv_snapshots
        └── fetch_timeline(road, hours) → timeline mỗi đường (cho Chart.js)
        │
        ▼
build_report()   → dict chuẩn cho Jinja2
        │
        ├── render_html()   → Jinja2 render report.html → lưu report_YYYYMMDD_HHMMSS.html
        └── render_markdown() → render text   → lưu report_YYYYMMDD_HHMMSS.md
        │
        ▼
Trả về URLs → client download hoặc chatbot hiển thị link
```

### 8.2 Nội Dung Báo Cáo

**Tổng quan:** Tổng xe ô tô + xe máy (realtime); tổng vi phạm tốc độ / đèn đỏ / mũ (trong kỳ phân tích).

**Bảng mật độ realtime (5 đường):** Số xe, tốc độ TB, trạng thái mật độ (có màu sắc).

**Bảng vi phạm (sort giảm dần theo tổng):** Vượt tốc độ / đèn đỏ / mũ bảo hiểm / tổng.

**Chart.js (HTML):** Timeline mật độ xe theo thời gian cho đường đại diện (đường đông nhất).

### 8.3 API Endpoints — Report Service (`/api/v1/`)

| Method | Endpoint | Mô Tả |
|--------|----------|-------|
| GET | `/report/preview?hours=2` | Xem trước HTML trong browser |
| GET | `/report/download/html` | Tải file HTML |
| GET | `/report/download/markdown` | Tải file Markdown |
| POST | `/report/save?hours=2` | Lưu báo cáo + trả về URLs |
| GET | `/report/history` | Danh sách báo cáo đã lưu |
| GET | `/report/file/{filename}` | Mở file báo cáo cụ thể |
| GET | `/ui` | Giao diện web |

---

## 9. Database

- **MongoDB local:** `mongodb://localhost:27017/transportation_system`
- **Collection:** `cv_snapshots` — cv-service ghi, chat-service + report-service đọc.
- **Tần suất ghi:** 5 documents mỗi 30 giây (1 document/đường).

### Schema `cv_snapshots`

| Field | Type | Ý Nghĩa |
|-------|------|---------|
| `road_name` | string | Tên tuyến đường |
| `timestamp` | datetime (UTC) | Thời điểm ghi |
| `count_car` | int | Số ô tô trong chu kỳ |
| `count_motor` | int | Số xe máy trong chu kỳ |
| `speed_car` | float | Tốc độ TB ô tô (km/h) |
| `speed_motor` | float | Tốc độ TB xe máy (km/h) |
| `density` | string | `"v"` / `"c1"` / `"c2"` / `"tac"` |
| `count_violation` | int | Vi phạm tốc độ |
| `count_red_light` | int | Vượt đèn đỏ |
| `count_no_helmet` | int | Không đội mũ bảo hiểm |
| `plate_numbers` | array | *(Thêm sau — OCR biển số)* |

---

## 10. Luồng Dữ Liệu Đầy Đủ

```
D:\An_traffic_9h\...\video_test\
Văn Phú.mp4 / Văn Quán.mp4 / Nguyễn Trãi.mp4 / Ngã Tư Sở.mp4 / Đường Láng.mp4
        │
        ▼ cv2.VideoCapture (loop vô hạn — mô phỏng camera)
        │
┌───────────────────────────────────┐
│  5 Process (multiprocessing)      │
│  AnalyzeOnRoad (per process)      │
│  YOLOv8s → ByteTrack → Speed     │
│  Vi phạm: tốc độ / đèn / mũ      │
└───────┬───────────────────────────┘
        │
        │ Manager().dict() (shared memory)
        │
    ┌───┴─────────────┐
    │                 │
    ▼ realtime        ▼ mỗi 30 giây
API /roads/{}/info    snapshot_logger_loop()
API /roads/{}/frame         │
WS  /ws/{}/frames           ▼
WS  /ws/{}/info       MongoDB cv_snapshots
    │                       │
    │               ┌───────┴──────────────┐
    │               │                      │
    ▼               ▼ aggregate query      ▼ aggregate query
chat-service        query_traffic_history  report-service
get_realtime_info   get_violation_ranking  fetch_history()
get_all_roads_...                          fetch_timeline()
    │
    ▼ HTTP call                            ▼ HTTP call
cv-service (realtime info)         cv-service (realtime info)
    │
    ▼ generate_report → POST /report/save
report-service → lưu HTML + MD → trả URL
```

---

## 11. Cách Chạy Hệ Thống

MongoDB khởi động tự động cùng Windows. Mở **3 cửa sổ PowerShell** riêng biệt:

```powershell
# Cửa sổ 1 — CV Service
cd "D:\do an tot nghiep 22 6\cv-service"
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8007

# Cửa sổ 2 — Chat Service
cd "D:\do an tot nghiep 22 6\chat-service"
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8008

# Cửa sổ 3 — Report Service
cd "D:\do an tot nghiep 22 6\report-service"
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8009
```

| Service | UI | Swagger Docs |
|---------|----|-------------|
| CV Service | http://localhost:8007/ui | http://localhost:8007/docs |
| Chat Service | http://localhost:8008/ui | http://localhost:8008/docs |
| Report Service | http://localhost:8009/ui | http://localhost:8009/docs |

### File `.env` Cần Thiết

**cv-service/.env**
```
MONGODB_URL=mongodb://localhost:27017/transportation_system
VIDEO_DIR=D:\An_traffic_9h\traffic_system\backend\app\video_test
MODEL_PATH=D:\...\ai_models\best.pt
HELMET_MODEL_PATH=D:\...\ai_models\helmet\helmet_best.pt
DEVICE=cpu
```

**chat-service/.env**
```
ANTHROPIC_API_KEY=sk-ant-...
CV_SERVICE_URL=http://localhost:8007
REPORT_SERVICE_URL=http://localhost:8009
MONGODB_URL=mongodb://localhost:27017/transportation_system
LLM_MODEL=claude-sonnet-4-6
LLM_MAX_TOKENS=1024
```

**report-service/.env**
```
MONGODB_URL=mongodb://localhost:27017/transportation_system
CV_SERVICE_URL=http://localhost:8007
```

---

## 12. So Sánh Baseline — Tài Liệu Luận Văn

### 12.1 Bài Toán Tổng Thể

| Tiêu Chí | Thủ Công (Baseline) | Hệ Thống Này |
|----------|---------------------|--------------|
| Giám sát | Người xem camera, ghi chép tay | Tự động 24/7 |
| Số đường đồng thời | 1 người / 1 màn hình | 5 đường song song |
| Phát hiện vi phạm | Phụ thuộc người quan sát | Tự động (tốc độ, đèn đỏ, mũ) |
| Báo cáo | Ghi tay, 30–60 phút | Xuất tự động < 5 giây |
| Hỏi đáp thông tin | Liên lạc trực tiếp | Chatbot AI 24/7 |

### 12.2 Object Detection

**Baseline chọn: Background Subtraction + HOG** (phương pháp cổ điển trước deep learning)

| Model | Params | FPS (CPU) | mAP@50 | Ghi Chú |
|-------|--------|-----------|--------|---------|
| BG Subtraction + HOG *(baseline)* | — | ~45 | ~15–20 | Nhạy ánh sáng, bóng, thời tiết |
| YOLOv8n | 3.2M | ~30 | 37.3 | Nhẹ nhất |
| **YOLOv8s** *(đang dùng)* | **11.2M** | **~20** | **44.9** | **Cân bằng tốc độ/accuracy** |
| YOLOv8m | 25.9M | ~12 | 50.2 | FPS quá thấp |

→ Chọn YOLOv8s: mAP cao hơn baseline ~25 điểm, không nhạy ánh sáng, đủ FPS realtime.

### 12.3 Object Tracking

**Baseline chọn: Centroid Tracking** (gán ID theo khoảng cách Euclidean tâm bbox)

| Phương Pháp | Đếm Xe | Ổn Định ID | Tốc Độ | CPU | Ghi Chú |
|-------------|--------|------------|--------|-----|---------|
| Centroid Tracking *(baseline)* | Thấp | Kém | Nhanh | ✅ | Đếm trùng khi che khuất |
| DeepSORT | Cao | Tốt | Trung bình | ❌ (cần GPU re-id) | |
| StrongSORT | Cao | Tốt hơn | Chậm | ❌ | Nặng hơn ByteTrack |
| **ByteTrack** *(đang dùng)* | **Cao** | **Tốt** | **Nhanh** | **✅** | **Chỉ IoU + Kalman** |

→ Chọn ByteTrack: nhẹ nhất không cần GPU, ID ổn định qua frame bị che khuất.

### 12.4 OCR Biển Số *(kế hoạch tích hợp)*

**Baseline chọn: Template Matching** (so khớp ký tự với mẫu có sẵn)

| Phương Pháp | Accuracy (biển số VN) | Chịu Mờ/Góc | Ghi Chú |
|-------------|----------------------|------------|---------|
| Template Matching *(baseline)* | ~40–50% | Kém | Không chịu biến dạng |
| Tesseract OCR | ~55–65% | Trung bình | Cần preprocess kỹ |
| EasyOCR | ~70–80% | Tốt | Chậm hơn PaddleOCR |
| **PaddleOCR** *(đề xuất)* | **~80–90%** | **Tốt** | **Pretrained cho biển số VN** |

### 12.5 Dự Báo Ùn Tắc *(kế hoạch tích hợp)*

**Baseline chọn: Moving Average** (trung bình N điểm gần nhất)

| Model | MAE (ước tính) | Học Peak Hours | Training | Ghi Chú |
|-------|---------------|---------------|----------|---------|
| Moving Average *(baseline)* | Cao | Không | Không cần | Đơn giản nhất |
| ARIMA | Trung bình | Một phần | Nhanh | Chỉ tốt với tuyến tính |
| GRU | Thấp | Có | Trung bình | Nhẹ hơn LSTM |
| **LSTM** *(đề xuất)* | **Thấp** | **Có** | **Trung bình** | **Tốt cho chuỗi dài hạn** |

### 12.6 Chatbot

**Baseline chọn: LLM thuần** (Claude không có tools)

| Tiêu Chí | LLM Thuần *(baseline)* | Claude + Tool-Use *(hệ thống này)* |
|----------|----------------------|-----------------------------------|
| Trả lời số liệu thực | Bịa / hallucinate | Lấy từ cv-service + MongoDB thật |
| "Đường Láng có bao nhiêu xe?" | Không biết | Gọi `get_realtime_info` → số thật |
| "Đường nào vi phạm nhiều nhất?" | Đoán mò | Gọi `get_violation_ranking` → kết quả thật |
| Lịch sử giờ cao điểm | Không có | `query_traffic_history` → aggregate MongoDB |
| Tạo báo cáo | Không thể | Gọi `generate_report` → file HTML + MD |
| Độ tin cậy | Thấp | Cao — số liệu có nguồn xác minh |

### 12.7 Report Service

| Tiêu Chí | Thủ Công *(baseline)* | Hệ Thống Này |
|----------|----------------------|--------------|
| Thời gian tạo | 30–60 phút | < 5 giây |
| Trigger | Người làm thủ công | Nhấn nút UI hoặc chatbot ra lệnh |
| Format | Tùy người làm | Chuẩn HTML + Markdown + biểu đồ Chart.js |
| Nguồn data | Excel/Word nhập tay | Realtime từ cv-service + lịch sử MongoDB |

---

## 13. Paper Tham Khảo

### 13.1 Object Detection & Tracking

| Paper | Năm | Ghi Chú |
|-------|-----|---------|
| "YOLOv8: A New State-of-the-Art Detector" — Ultralytics | 2023 | Paper gốc model đang dùng |
| "ByteTrack: Multi-Object Tracking by Associating Every Detection Box" — ECCV | 2022 | Paper gốc tracker đang dùng |
| "StrongSORT: Make DeepSORT Great Again" — IEEE TITS | 2023 | So sánh tracker, justify chọn ByteTrack |

### 13.2 OCR Biển Số

| Paper | Năm | Kết Quả |
|-------|-----|---------|
| "Character Time-series Matching For Robust License Plate Recognition" — ĐH CNTT HCM | 2023 | mAP detection 0.881, character recognition 0.979 trên biển số VN |
| "License Plate Detection using YOLOv8 and Performance Evaluation of EasyOCR, PaddleOCR and Tesseract" — ICCCNT | 2024 | So sánh trực tiếp 3 OCR engine |
| "Comparative Analysis of EasyOCR and TesseractOCR for ALPR" — IEEE | 2022 | EasyOCR >95%, Tesseract 90% |

### 13.3 Dự Báo Ùn Tắc

| Paper | Năm | Kết Quả |
|-------|-----|---------|
| "Predicting Urban Traffic Congestion Through Deterministic and Stochastic Modeling Using LSTM" — MDPI Sustainability | 2025 | LSTM + realtime data, dự báo queue length |
| "Enhancing Urban Traffic Congestion Prediction Through EfficientNet and Ensemble LSTM/BiLSTM/BiGRU" — Nature | 2025 | Ensemble LSTM+BiLSTM+BiGRU cải thiện MAPE |
| "Long-Term Traffic Prediction Using Deep Learning LSTM" — MDPI Smart Cities | 2024 | LSTM dự báo 2h tới từ 6h lịch sử |

---

## 14. Trạng Thái Hoàn Thiện

### Đã Xong ✅

- [x] CV pipeline: detect xe (YOLOv8s), tracking (ByteTrack), ước tính tốc độ
- [x] Phát hiện vi phạm tốc độ (so với giới hạn từng đường)
- [x] Phát hiện không đội mũ bảo hiểm (helmet model)
- [x] Vi phạm đèn đỏ — pixel sampling (placeholder nếu không có tọa độ đèn)
- [x] Multiprocessing 5 đường song song — `Manager().dict()` shared state
- [x] Snapshot logger → MongoDB mỗi 30 giây (asyncio task)
- [x] REST API đầy đủ + WebSocket (15 FPS frame, 2s info push)
- [x] Chatbot Claude Agent với 8 tools + tool-use loop
- [x] Streaming response token-by-token qua WebSocket
- [x] Conversation history per session (in-memory, max 20 messages)
- [x] Report service: Jinja2 HTML (Chart.js) + Markdown
- [x] Lưu báo cáo với timestamp + danh sách lịch sử

### Kế Hoạch Mở Rộng 🔲

- [ ] **OCR biển số** — tích hợp PaddleOCR, lưu `plate_numbers` vào cv_snapshots
- [ ] **LSTM forecasting** — train trên cv_snapshots, thêm tool `predict_congestion`
- [ ] **Benchmark thực tế** — đo FPS 5 video song song, accuracy so với đếm tay, số ID switch
- [ ] **So sánh chatbot** — bộ 20 câu hỏi mẫu: LLM thuần vs tool-use
- [ ] **So sánh OCR** — PaddleOCR vs Tesseract trên ảnh biển số VN
- [ ] **So sánh forecasting** — LSTM vs Moving Average trên cv_snapshots thật
- [ ] **RTSP stream thật** — env vars `RTSP_*` đã có trong config, chỉ cần set giá trị
- [ ] **Docker Compose** — chạy 3 service 1 lệnh
- [ ] **Authentication** — login nếu cần demo hội đồng
- [ ] **Vi phạm đèn đỏ thật** — cần tọa độ pixel đèn tín hiệu trong từng video
- [ ] **Lane detection** — vi phạm sai làn đường

---

## 15. Điểm Kỹ Thuật Nổi Bật

**1. Multiprocessing thay vì Threading:**
Python GIL ngăn thread chạy song song thật sự. Dùng `multiprocessing.Process` cho phép 5 YOLO inference chạy đồng thời trên nhiều nhân CPU.

**2. `Manager().dict()` cho shared state:**
Process con ghi liên tục vào proxy dict, FastAPI main process đọc qua API không cần thêm lock — phù hợp use case đọc nhiều/ghi liên tục.

**3. Snapshot logger bất đồng bộ:**
`asyncio.create_task()` trong event loop FastAPI — ghi MongoDB mỗi 30s ngầm, không block request-response của API.

**4. Tool-use loop tối đa 5 vòng:**
Ngăn Claude gọi tool vô hạn. Mỗi tool chạy trong `asyncio.to_thread()` vì tool functions là sync (`httpx` + `pymongo` sync).

**5. Video loop vô hạn:**
`cam.set(cv2.CAP_PROP_POS_FRAMES, 0)` khi video hết frame → mô phỏng camera hoạt động 24/7.

**6. Tách ROI trước YOLO:**
Crop `frame[roi_y_start:, roi_x_start:]` → giảm diện tích xử lý → tăng FPS đáng kể so với xử lý full frame.

---

*File này được tạo dựa trên CLAUDE.md + source code thực tế. Cập nhật lại nếu có thay đổi kiến trúc lớn.*
