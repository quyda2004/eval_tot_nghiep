# Hướng Dẫn Test CV Modules

Mở trình duyệt: **http://localhost:8007/test**

> Trang test tự load video thẳng từ server — **không cần upload file**.
> Chọn đường → video chạy ngay → tua đến frame cần test → chụp → test.

---

## Link video test (click để xem trong browser)

> ⚠️ Cần cv-service đang chạy (port 8007) thì link mới mở được.

| Đường | Link xem video | Link stream |
|-------|---------------|------------|
| Văn Phú | [▶ Mở Văn Phú](http://localhost:8007/api/v1/test/video/Văn Phú.mp4) | `/api/v1/test/video/Văn Phú.mp4` |
| Văn Quán | [▶ Mở Văn Quán](http://localhost:8007/api/v1/test/video/Văn Quán.mp4) | `/api/v1/test/video/Văn Quán.mp4` |
| Nguyễn Trãi | [▶ Mở Nguyễn Trãi](http://localhost:8007/api/v1/test/video/Nguyễn Trãi.mp4) | `/api/v1/test/video/Nguyễn Trãi.mp4` |
| Ngã Tư Sở | [▶ Mở Ngã Tư Sở](http://localhost:8007/api/v1/test/video/Ngã Tư Sở.mp4) | `/api/v1/test/video/Ngã Tư Sở.mp4` |
| Đường Láng | [▶ Mở Đường Láng](http://localhost:8007/api/v1/test/video/Đường Láng.mp4) | `/api/v1/test/video/Đường Láng.mp4` |

---

## Bước 0 — Khởi động cv-service

```bash
cd cv-service
uvicorn app.main:app --port 8007 --reload
```

---

## Module 1 — Vehicle Detection ✅

**Test:**
1. Mở http://localhost:8007/test → tab **🚗 Vehicle Detection**
2. Panel trái: click tên đường (VD: **Đường Láng**) → video tự load
3. Kéo thanh seek hoặc nhấn Play → dừng ở frame có nhiều xe
4. Nhấn **📷 Chụp frame hiện tại**
5. Nhấn **▶ Chạy Vehicle Detection**
6. Xem ảnh annotated + đếm số xe theo loại

**Kết quả đọc như nào:**
- Box xanh dương = car
- Box đỏ = motorcycle
- Box xanh lá = bus
- Box xanh ngọc = truck
- Số sau tên = confidence (càng gần 1 càng chắc)

**Nếu lỗi `Model không tồn tại`:** Kiểm tra `MODEL_PATH` trong `cv-service/.env`

---

## Module 2 — Helmet Detection ✅

**Test:**
1. Tab **⛑️ Helmet Detection**
2. Chọn đường → tua đến frame có xe máy thấy rõ người ngồi
3. Nhấn **📷 Chụp frame**
4. Nhấn **▶ Chạy Helmet Check**

**Kết quả:**
- Box đỏ + "NO HELMET" = vi phạm không đội mũ
- Box xanh lá + "HELMET OK" = có mũ
- Đường kẻ ngang giữa box = ranh giới crop phần đầu người lái

**Nếu không detect xe máy:** Ảnh quá xa, xe quá nhỏ → thử ảnh gần hơn

**Nếu lỗi `Helmet model không có`:** Kiểm tra `HELMET_MODEL_PATH` trong `.env`

---

## Module 3 — Red Light Detection ✅

**Test:**
1. Tab **🔴 Red Light**
2. Chọn đường → tua đến frame **đèn đỏ đang bật sáng**
3. Nhấn **📷 Chụp frame**
4. **Click vào vị trí đèn đỏ** trên ảnh preview (panel trái) → vòng tròn đỏ hiện ra
5. Nhấn **▶ Kiểm tra đèn**

**Kết quả:**
- 🔴 ĐÈN ĐỎ = R > 150, G < 80, B < 80 → đèn đang đỏ
- 🟢 KHÔNG ĐỎ = màu sắc không thỏa điều kiện

**Mục đích chính của bước test này:** Tìm đúng tọa độ (X, Y) của đèn cho từng video, sau đó điền vào `config.py`:

```python
# cv-service/app/core/config.py
def get_traffic_light_config(road_name: str) -> dict:
    configs = {
        "Đường Láng":  {"light_pixel": (320, 45),  "stop_line_y": 300},
        "Ngã Tư Sở":   {"light_pixel": (410, 60),  "stop_line_y": 280},
        # ... điền tiếp các đường còn lại
    }
    return configs.get(road_name, {"light_pixel": None, "stop_line_y": None})
```

> **Tip:** Thử click vào nhiều vị trí khác nhau trên đèn (center của bóng đèn đỏ) cho đến khi kết quả trả về 🔴

---

## Module 4 — Wrong Way Detection ✅

**Test:**
1. Tab **↩️ Wrong Way**
2. Chọn đường → tua đến frame có xe di chuyển rõ
3. Nhấn **📷 Chụp F1** (Frame 1)
4. Tua thêm ~1–2 giây → nhấn **📷 Chụp F2** (Frame 2)
5. Chọn chiều hợp lệ (quan sát xe đang đi theo hướng nào trong video)
6. Nhấn **▶ Kiểm tra ngược chiều**

**Kết quả (trên Frame 2):**
- Mũi tên = hướng di chuyển từ Frame 1 → Frame 2
- Box xanh lá + "OK" = xe đi đúng chiều
- Box đỏ + "NGUOC CHIEU" = xe đi ngược chiều

**Mục đích:** Xác định đúng chiều hợp lệ cho từng video, sau đó điền vào `config.py`:

```python
# cv-service/app/core/config.py
VALID_DIRECTIONS = {
    "Đường Láng":  (0, 1),   # xe đi từ trên xuống  (0,1)
    "Ngã Tư Sở":   (0, 1),
    "Nguyễn Trãi": (0, 1),
    "Văn Quán":    (1, 0),   # xe đi từ trái sang phải  (1,0)
    "Văn Phú":     (0, 1),
}
```

| Chiều trong UI | Vector config |
|---|---|
| ↓ Xuống | `(0, 1)` |
| ↑ Lên | `(0, -1)` |
| → Phải | `(1, 0)` |
| ← Trái | `(-1, 0)` |

---

## Sau khi test xong — việc cần làm

| Module | Việc cần làm sau test |
|--------|----------------------|
| Vehicle | Không cần làm thêm — đang chạy tự động |
| Helmet | Không cần làm thêm — đang chạy tự động |
| Red Light | Điền `light_pixel` và `stop_line_y` vào `config.py` cho từng đường |
| Wrong Way | Điền `VALID_DIRECTIONS` vào `config.py` cho từng đường |

---

## Các module chưa test được (cần training/cài thêm)

| Module | Lý do chưa có | Việc cần làm |
|--------|--------------|--------------|
| Plate Detection | Chưa có model | Train YOLOv8n trên Colab (dataset Roboflow VN) |
| OCR biển số | Chưa cài PaddleOCR | `pip install paddlepaddle paddleocr` |
| LSTM Forecasting | Chưa có data | Thu thập cv_snapshots 2–3 ngày rồi train |
