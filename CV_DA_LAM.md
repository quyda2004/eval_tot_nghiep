# Computer Vision — Chi Tiết Các Phần ĐÃ LÀM
## Đọc từng dòng code thực tế trong `cv-service/`

---

## Tổng Quan Pipeline Đã Chạy Được

```
Video file (.mp4)
    │
    ▼ cv2.VideoCapture → resize 600×400 → FPS counter
    │
    ▼ Crop ROI (cắt vùng quan sát)
    │
    ▼ YOLOv8s SpeedEstimator + ByteTrack
    │   → ids, boxes, classes, speeds
    │
    ├── post_processing()
    │       → đếm xe, thu tốc độ, phát hiện vượt tốc
    │
    ├── _check_red_light()          → đèn đỏ? (pixel sampling)
    ├── _check_stop_line_violations() → xe qua vạch khi đèn đỏ?
    ├── _detect_helmets()           → xe máy không đội mũ?
    │
    ├── draw_info_to_frame_output() → vẽ bbox, label, ROI, text
    │
    └── update_data() mỗi 30 giây
            → tính avg → ghi vào shared_data (Manager.dict)
            → snapshot_logger ghi MongoDB
```

---

## Module 1 — Video Reader + FPS Counter

**File:** `AnalyzeOnRoadBase.py` dòng 336–377

**Làm được gì:**
- Mở file video bằng `cv2.VideoCapture`
- Resize về **600×400** cố định mỗi frame
- Đếm FPS thực tế theo thời gian giữa 2 frame
- **Loop vô hạn** khi video hết: `cam.set(cv2.CAP_PROP_POS_FRAMES, 0)` → mô phỏng camera 24/7

```python
# dòng 354–355
if not check:
    cam.set(cv2.CAP_PROP_POS_FRAMES, 0)   # reset về đầu → loop
    continue

# dòng 358–360
delta = (time_now - self.time_pre_for_fps).total_seconds()
fps = round(1 / delta) if delta > 0 else 0
```

**FPS hiển thị trên frame:**
```python
# dòng 361–364
cvzone.putTextRect(cap, f"FPS: {fps}", (516, 20),
                   scale=1.1, thickness=2,
                   colorT=(0, 255, 100), colorR=(50, 50, 50))
```

---

## Module 2 — ROI Region (Vùng Quan Sát)

**File:** `AnalyzeOnRoadBase.py` dòng 47–49, 73–74 | `config.py` dòng 64–70

**Làm được gì:**
- Mỗi đường có 1 **polygon ROI riêng** (4–5 điểm tọa độ)
- Frame được **crop** trước khi đưa vào YOLO: `frame[roi_y_start:, roi_x_start:]`
- Chỉ vẽ và đếm xe **bên trong polygon** (dùng `cv2.pointPolygonTest`)

**5 ROI đã cấu hình:**
```python
# config.py dòng 64–70
REGIONS = [
    np.array([[50,400],[50,320],[390,130],[550,220],[480,400]]),   # Văn Phú
    np.array([[140,400],[400,200],[550,200],[530,400]]),            # Văn Quán
    np.array([[50,400],[50,340],[400,125],[530,185],[470,400]]),   # Nguyễn Trãi
    np.array([[230,400],[90,260],[350,200],[600,320],[600,400]]),  # Ngã Tư Sở
    np.array([[50,400],[50,265],[370,130],[540,130],[490,400]]),   # Đường Láng
]
```

**Crop trước khi infer:**
```python
# dòng 73–74 (init)
self.roi_y_start = 130
self.roi_x_start = 50

# dòng 234 (process_single_frame)
self.frame_predict = self.frame_output[self.roi_y_start:, self.roi_x_start:]
self.speed_tool.process(self.frame_predict.copy())  # YOLO chỉ thấy ROI crop
```

**Lý do crop:** Giảm diện tích xử lý → tăng FPS, loại bỏ vùng trời/background không cần thiết.

---

## Module 3 — Vehicle Detection (YOLOv8s)

**File:** `AnalyzeOnRoadBase.py` dòng 35–45 | `config.py` dòng 54–60

**Model:** `best.pt` — YOLOv8s pretrained COCO

**Classes detect:**
- `class 0` = car (ô tô)
- `class 1` = motorbike (xe máy)

**Khởi tạo:**
```python
# dòng 35–45
self.speed_tool = solutions.SpeedEstimator(
    model=model_path,          # best.pt
    tracker="bytetrack.yaml",  # ByteTrack tích hợp
    verbose=False,
    show=False,
    device=device,             # "cpu"
    iou=0.3,                   # IoU threshold NMS
    conf=0.2,                  # confidence threshold (thấp để bắt nhiều xe)
    meter_per_pixel=meter_per_pixel,
    max_hist=20,               # lịch sử 20 frame để tính tốc độ
)
```

**Inference:**
```python
# dòng 235
self.speed_tool.process(self.frame_predict.copy())
```

**Lấy kết quả sau detect:**
```python
# dòng 249–257 (post_processing)
track_data  = self.speed_tool.track_data   # boxes + ids + classes
speeds_dict = self.speed_tool.spd          # {track_id: speed_km/h}
ids     = track_data.id.cpu().numpy().astype(np.int32)
classes = track_data.cls.cpu().numpy().astype(np.int32)
boxes   = track_data.xyxy.cpu().numpy().astype(np.int32)
```

---

## Module 4 — Object Tracking (ByteTrack)

**File:** `AnalyzeOnRoadBase.py` dòng 35–45, 83–87, 264–290

**Tracker:** ByteTrack (tích hợp trong Ultralytics, config `bytetrack.yaml`)

**Làm được gì:**
- Gán `track_id` ổn định cho từng xe qua nhiều frame
- Không cần GPU (chỉ dùng IoU + Kalman Filter)
- `max_hist=20` → lưu 20 frame gần nhất để tính quãng đường → tốc độ

**Tránh đếm trùng bằng `ids_old`:**
```python
# dòng 264 (init)
ids_old = self.ids_old  # set() lưu track_id đã xử lý trong chu kỳ 30s

# dòng 269–270 (collect_speeds)
if ids_old:
    new_ids = new_ids[~np.isin(new_ids, list(ids_old))]  # bỏ id đã xử lý
```

→ Mỗi xe chỉ được đếm **1 lần** trong chu kỳ 30 giây, không bị đếm lại mỗi frame.

**Reset sau mỗi 30 giây:**
```python
# dòng 219
self.ids_old.clear()
```

---

## Module 5 — Vehicle Counting

**File:** `AnalyzeOnRoadBase.py` dòng 259–262, 191–226 | `frame_utils.py` dòng 17–27

**Làm được gì:**
- Đếm ô tô + xe máy **từng frame** → tích lũy vào list
- Tính **trung bình** mỗi 30 giây → `count_car_display`, `count_motor_display`

**Đếm mỗi frame:**
```python
# dòng 259–262
car_mask   = (classes == 0)
motor_mask = (classes == 1)
self.list_count_car.append(int(np.sum(car_mask)))      # số ô tô frame này
self.list_count_motor.append(int(np.sum(motor_mask)))  # số xe máy frame này
```

**Tính avg mỗi 30 giây:**
```python
# dòng 198–206 (update_data)
(count_car_display, speed_car_display,
 count_motor_display, speed_motor_display) = avg_none_zero_batch(
    self.list_count_car, self.list_speed_car,
    self.list_count_motor, self.list_speed_motor,
)
```

**Hàm avg (`frame_utils.py` dòng 17–27):**
```python
def avg_none_zero_batch(car_counts, car_speeds, motor_counts, motor_speeds):
    def _avg(lst):
        non_zero = [x for x in lst if x > 1]   # ⚠️ lọc > 1 (bỏ 0 và 1)
        return (sum(non_zero) // len(non_zero)) if non_zero else 0
    return (_avg(car_counts), _avg(car_speeds), _avg(motor_counts), _avg(motor_speeds))
```

> ⚠️ **Bug nhỏ:** Filter `x > 1` bỏ mất count = 1. Khi đường rất vắng chỉ 1 xe → bị tính = 0.

**Ghi vào shared_data (truyền qua API):**
```python
# AnalyzeOnRoad.py dòng 36–37
self.info_dict["count_car"]   = self.count_car_display
self.info_dict["count_motor"] = self.count_motor_display
```

---

## Module 6 — Speed Estimation

**File:** `AnalyzeOnRoadBase.py` dòng 35–45, 266–285 | `config.py` dòng 72

**Nguyên lý:** `speed = pixel_distance × meter_per_pixel × FPS × 3.6`

**Hệ số `meter_per_pixel` mỗi đường:**
```python
# config.py dòng 72
METER_PER_PIXELS = [0.05, 0.15, 0.42, 0.15, 0.1]
# thứ tự:          Văn Phú Văn Quán Nguyễn Trãi Ngã Tư Sở Đường Láng
```

**Lấy tốc độ từ ByteTrack:**
```python
# dòng 273–274
spd_arr = np.array([speeds_dict.get(int(i), 0.0) for i in new_ids], dtype=np.float32)
valid_mask = spd_arr > 0.0   # bỏ xe đứng yên (speed = 0)
```

**Tích lũy vào list:**
```python
# dòng 285–288
if car_speeds:
    self.list_speed_car.extend(car_speeds)
if motor_speeds:
    self.list_speed_motor.extend(motor_speeds)
```

**Avg mỗi 30s → `speed_car_display`, `speed_motor_display`** → ghi API + MongoDB.

---

## Module 7 — Speed Violation Detection

**File:** `AnalyzeOnRoadBase.py` dòng 89–96, 266–290 | `config.py` dòng 106–118

**Giới hạn tốc độ từng đường:**
```python
# config.py dòng 106–112
SPEED_LIMITS = {
    "Đường Láng":  {"car": 50, "motor": 40},
    "Ngã Tư Sở":   {"car": 50, "motor": 40},
    "Nguyễn Trãi": {"car": 60, "motor": 50},
    "Văn Quán":    {"car": 40, "motor": 30},
    "Văn Phú":     {"car": 40, "motor": 30},
}
```

**Phát hiện vi phạm:**
```python
# dòng 280–281
viol_mask = valid_speeds > speed_limit     # so sánh từng xe với giới hạn
count_violation += int(np.sum(viol_mask))  # tổng xe vượt tốc trong frame
violation_ids.update(valid_ids[viol_mask]) # lưu track_id vi phạm
```

**Tích lũy suốt 30 giây:**
```python
# dòng 289–290
self.count_violation_batch += car_v + motor_v
self.violation_ids_batch.update(...)
```

**Reset sau 30s:**
```python
# dòng 220 (update_data)
self.count_violation_batch = 0
self.violation_ids_batch.clear()
```

**Hiển thị trên frame:**
```python
# dòng 311–313 (draw_info_to_frame_output)
is_v   = spd > 0 and spd > lim
color  = self.color_violation if is_v else ...   # cam nếu vi phạm
label  = f"! {spd} km/h" if is_v else f"{spd} km/h"
```
→ Xe vi phạm: **chấm + label cam**, xe bình thường: xanh/đỏ theo loại.

---

## Module 8 — Helmet Detection (Không đội mũ)

**File:** `AnalyzeOnRoadBase.py` dòng 107–121, 159–187

**Model:** `helmet_best.pt` (YOLO custom, class 3 = `no_helmet`)

**Pipeline chi tiết:**
```
Tracking result → lọc chỉ lấy xe máy (class == 1)
    ↓
Với từng xe máy chưa check (không có trong helmet_checked_ids):
    ↓
Crop phần trên của bbox xe máy (1/2 trên = vùng đầu người lái)
    crop = frame[y1 : y1 + (y2-y1)//2, x1:x2]
    ↓
Đưa crop vào helmet_model inference
    ↓
Nếu detect được class 3 (no_helmet):
    count_no_helmet_batch++
    no_helmet_ids_batch.add(track_id)
    ↓
Đánh dấu track_id vào helmet_checked_ids
→ không check lại xe này trong chu kỳ 30s
```

**Code:**
```python
# dòng 161–187
def _detect_helmets(self, frame_roi):
    motor_mask  = (self.classes == 1)
    motor_boxes = self.boxes[motor_mask]
    motor_ids   = self.ids[motor_mask]

    for box, track_id in zip(motor_boxes, motor_ids):
        if int(track_id) in self.helmet_checked_ids:
            continue                        # đã check rồi → bỏ qua

        x1, y1, x2, y2 = box
        y2_crop = min(h, y1 + (y2-y1)//2)  # chỉ crop nửa trên (đầu)
        crop = frame_roi[y1:y2_crop, x1:x2]

        results = self.helmet_model(crop, verbose=False)
        for r in results:
            detected_cls = r.boxes.cls.cpu().numpy().astype(int)
            if 3 in detected_cls:           # class 3 = no_helmet
                self.count_no_helmet_batch += 1
                self.no_helmet_ids_batch.add(int(track_id))
            self.helmet_checked_ids.add(int(track_id))
            break
```

**Điều kiện chạy:** Chỉ chạy khi `helmet_model_path` có trong `.env` và file tồn tại.

---

## Module 9 — Red Light Violation (Code xong, chưa config)

**File:** `AnalyzeOnRoadBase.py` dòng 98–105, 131–157

**Làm được gì (code đã viết):**

**Bước 1 — Kiểm tra đèn đỏ:**
```python
# dòng 133–144
def _check_red_light(self, frame) -> bool:
    if self.traffic_light_pixel is None:
        return False          # ← HIỆN TẠI LUÔN DỪNG Ở ĐÂY

    x, y = self.traffic_light_pixel
    # Lấy vùng 3×3 pixel tại tọa độ đèn
    region = frame[y-1:y+2, x-1:x+2].astype(np.float32)
    b, g, r = region[:,:,0].mean(), region[:,:,1].mean(), region[:,:,2].mean()
    return r > 150 and g < 80 and b < 80   # đèn đỏ nếu kênh R cao, G+B thấp
```

**Bước 2 — Kiểm tra xe qua vạch:**
```python
# dòng 146–157
def _check_stop_line_violations(self):
    if not self.is_red or self.stop_line_y is None:
        return               # ← CŨNG DỪNG Ở ĐÂY vì is_red luôn False

    # Tính tâm y của từng xe (có cộng roi_y_start để ra tọa độ frame gốc)
    cy_full = ((self.boxes[:,1] + self.boxes[:,3]) // 2) + self.roi_y_start

    for i, track_id in enumerate(self.ids):
        if track_id in self.crossed_ids:
            continue          # đã đếm rồi → bỏ
        if int(cy_full[i]) >= self.stop_line_y:   # xe qua vạch dừng
            self.crossed_ids.add(int(track_id))
            self.count_red_light_batch += 1
```

**Tại sao chưa hoạt động:**
```python
# config.py dòng 121–122
def get_traffic_light_config(road_name: str) -> dict:
    return {"light_pixel": None, "stop_line_y": None}   # ← chưa điền
```

**Để kích hoạt:** Chỉ cần xem từng video, tìm tọa độ pixel đèn tín hiệu và tọa độ y vạch dừng, rồi điền vào config. Không cần thêm code hay train model.

---

## Module 10 — Vẽ Thông Tin Lên Frame

**File:** `AnalyzeOnRoadBase.py` dòng 292–332

**Làm được gì:**

**a) Vẽ label tốc độ trên từng xe:**
```python
# dòng 307–316
for idx in valid_list:   # chỉ xe bên trong ROI polygon
    tid = self.ids[idx]
    spd = self.speeds.get(tid, 0)
    is_v = spd > 0 and spd > speed_limit
    color = cam nếu vi phạm / đỏ nếu motor / xanh nếu car
    label = f"! {spd} km/h" nếu vi phạm else f"{spd} km/h"
    cv2.putText(...)    # text tốc độ
    cv2.circle(...)     # chấm tròn tại tâm xe
```

**b) Vẽ đường viền ROI:**
```python
# dòng 319
cv2.polylines(self.frame_output, [self.region_pts],
              isClosed=True, color=(0,255,255), thickness=4)
# → đường viền CYAN bao quanh vùng quan sát
```

**c) Text thống kê góc trái trên:**
```python
# dòng 321–329
info_lines = [
    (f"Xe may: {count_motor} xe  {speed_motor} km/h",  RED),
    (f"Oto:    {count_car} xe    {speed_car} km/h",    BLUE),
    (f"Vuot toc: {count_violation}",                    ORANGE),
    (f"Vuot den: {count_red_light}",                    RED),
    (f"Khong mu: {count_no_helmet}",                    DARK_RED),
]
for i, (text, color) in enumerate(info_lines):
    cv2.putText(self.frame_output, text, (8, 22 + i*22), ...)
```

---

## Module 11 — Chu Kỳ Cập Nhật 30 Giây

**File:** `AnalyzeOnRoadBase.py` dòng 191–226

**Làm được gì:**
- Gom toàn bộ data frame trong 30s → tính trung bình → chốt display
- Reset sạch batch counters → bắt đầu chu kỳ mới

```python
def update_data(self):
    self.update_for_frame()               # ghi frame_dict mỗi frame

    if delta_time >= 30 giây:
        # Tính avg
        count_car_display, speed_car_display,
        count_motor_display, speed_motor_display = avg_none_zero_batch(...)

        # Chốt vi phạm
        count_violation_display  = count_violation_batch
        count_red_light_display  = count_red_light_batch
        count_no_helmet_display  = count_no_helmet_batch

        self.update_for_vehicle()         # ghi info_dict → API + MongoDB

        # Reset
        list_count_car.clear()
        list_count_motor.clear()
        list_speed_car.clear()
        list_speed_motor.clear()
        ids_old.clear()
        count_violation_batch = 0
        count_red_light_batch = 0
        count_no_helmet_batch = 0
        violation_ids_batch.clear()
        no_helmet_ids_batch.clear()
        crossed_ids.clear()
        helmet_checked_ids.clear()
```

---

## Module 12 — Shared State (Multiprocessing)

**File:** `AnalyzeOnRoad.py` | `AnalyzeOnRoadForMultiProcessing.py`

**Làm được gì:**
- Mỗi đường chạy trong **1 Process riêng** → 5 Process song song
- Dùng `Manager().dict()` để process con ghi, FastAPI main process đọc

**2 shared dict mỗi đường:**

```python
info_dict = Manager().dict({
    "count_car": 0, "count_motor": 0,
    "speed_car": 0, "speed_motor": 0,
    "count_violation": 0, "count_red_light": 0, "count_no_helmet": 0,
    "violation_ids": [], "red_light_ids": [], "no_helmet_ids": [],
})
frame_dict = Manager().dict({"frame": ""})  # JPEG numpy array
```

**Process con ghi mỗi frame:**
```python
# AnalyzeOnRoad.py dòng 27–31
def update_for_frame(self):
    self.frame_dict["frame"] = self.frame_output   # numpy array → shared

# dòng 34–45
def update_for_vehicle(self):   # gọi mỗi 30s
    self.info_dict["count_car"]   = self.count_car_display
    self.info_dict["count_motor"] = self.count_motor_display
    # ... tất cả fields
```

**FastAPI đọc qua API:**
```python
# AnalyzeOnRoadForMultiProcessing.py dòng 135–138
def get_info_road(self, road_name) -> dict:
    return dict(self.shared_data[road_name]["info"])

def get_frame_road(self, road_name) -> bytes:
    raw = self.shared_data[road_name]["frame"].get("frame", b"")
    return convert_frame_to_byte(raw)   # numpy → JPEG bytes
```

---

## Module 13 — MongoDB Snapshot Logger

**File:** `snapshot_logger.py`

**Làm được gì:**
- Asyncio task chạy ngầm trong FastAPI event loop
- Mỗi **30 giây** → đọc shared_data 5 đường → insert 5 documents vào MongoDB

```python
async def snapshot_logger_loop(shared_data, names, interval=30):
    while True:
        await asyncio.sleep(30)
        docs = []
        for name in names:
            info = dict(shared_data[name]["info"])
            docs.append({
                "road_name":       name,
                "timestamp":       datetime.now(timezone.utc),
                "count_car":       int(info["count_car"]),
                "count_motor":     int(info["count_motor"]),
                "speed_car":       float(info["speed_car"]),
                "speed_motor":     float(info["speed_motor"]),
                "count_violation": int(info["count_violation"]),
                "count_red_light": int(info["count_red_light"]),
                "count_no_helmet": int(info["count_no_helmet"]),
            })
        await collection.insert_many(docs)
```

> ⚠️ **Thiếu:** Field `density` không được ghi vào snapshot. Schema trong CLAUDE.md nói phải có.

---

## Tóm Tắt: Cái Gì Đang Chạy Thật Sự

| Module | Hoạt động 100% | Ghi chú |
|--------|---------------|---------|
| Video reader + loop vô hạn | ✅ | |
| ROI crop + polygon filter | ✅ | |
| YOLOv8s detect xe | ✅ | conf=0.2, iou=0.3 |
| ByteTrack tracking | ✅ | max_hist=20 |
| Đếm xe (car + motor) | ✅ | avg mỗi 30s |
| Ước tính tốc độ | ✅ | meter_per_pixel per road |
| Phát hiện vượt tốc độ | ✅ | per road speed limit |
| Helmet detection | ✅ | cần helmet_best.pt |
| Vẽ bbox + label + ROI lên frame | ✅ | |
| FPS counter trên frame | ✅ | |
| Multiprocessing 5 đường | ✅ | Manager().dict() |
| Snapshot → MongoDB mỗi 30s | ✅ | thiếu field `density` |
| Red light detection | ⚠️ | code xong, traffic_light_pixel=None |
| OCR biển số | ❌ | chưa có |
| Wrong-way detection | ❌ | chưa có |
| LSTM forecasting | ❌ | chưa có |
