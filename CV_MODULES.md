# CV_MODULES.md — Chi Tiết 8 Bài Toán Con trong CV Service

> File này mô tả từng bài toán con trong `cv-service`, bao gồm:
> baseline, thuật toán đang dùng, data cần train, metric đánh giá.
> Mỗi module được train/thực nghiệm riêng trên Google Colab rồi tích hợp vào project.

---

## Module 1 — Vehicle Detection (Phát hiện xe)

### Bài toán
Phát hiện xe ô tô, xe máy, xe tải, xe buýt trong frame video camera giao thông.

### Baseline
**Background Subtraction + HOG (Histogram of Oriented Gradients)**
- Trừ nền (MOG2/KNN) để tách vùng chuyển động → HOG feature → SVM classify
- Không cần GPU, từng là tiêu chuẩn trước deep learning
- Điểm yếu: nhạy với ánh sáng thay đổi, bóng xe, thời tiết, xe dừng bị bỏ sót

### Thuật toán đang dùng
**YOLOv8s** (Ultralytics, pretrained COCO)
- One-stage detector, xử lý toàn frame trong 1 lần forward pass
- Detect 4 class: `car (0)`, `motorbike (1)`, `truck (2)`, `bus (3)`
- Chạy qua `solutions.SpeedEstimator` của Ultralytics (tích hợp sẵn ByteTrack)
- Tham số: `conf=0.2`, `iou=0.3`, `device=cpu`

### Data
| Dataset | Nguồn | Ghi Chú |
|---|---|---|
| **COCO 2017** | pretrained trong `yolov8s.pt` | 118K ảnh, 80 class, đã có car/motorbike/truck/bus |
| Vietnam Traffic (Roboflow) | Roboflow Universe | Fine-tune nếu cần cải thiện với điều kiện VN |
| UA-DETRAC | https://detrac-db.rit.albany.edu | 140K frame, benchmark detection xe |

> Hiện tại dùng pretrained COCO — **không cần train lại** trừ khi muốn fine-tune cho điều kiện Hà Nội.

### Metric đánh giá
| Metric | Mô tả | Baseline (HOG) | YOLOv8s |
|---|---|---|---|
| **mAP@50** | Mean Average Precision tại IoU=0.5 | ~15–20 | 44.9 |
| **mAP@50:95** | mAP trung bình nhiều ngưỡng IoU | ~8–12 | 28.6 |
| **Precision** | Detection đúng / tổng detection | Thấp | ~75% |
| **Recall** | Xe thật được phát hiện / tổng xe thật | Thấp | ~65% |
| **FPS (CPU)** | Frame per second | ~45 (kém chính xác) | ~20 |

### Cách đo thực tế
1. Chọn đoạn video 2 phút, đếm tay số xe thật từng loại
2. Chạy hệ thống → so sánh `count_car`, `count_motor` với đếm tay
3. Tính Precision/Recall trên ~200 frame có gán nhãn

---

## Module 2 — Vehicle Tracking & Counting (Theo dõi và đếm xe)

### Bài toán
Gán ID ổn định cho từng xe qua nhiều frame → đếm số xe trong chu kỳ 30 giây, không đếm trùng cùng một xe.

### Baseline
**Centroid Tracking**
- Mỗi frame: tính tâm bbox → gán ID theo khoảng cách Euclidean nhỏ nhất
- Điểm yếu: ID bị mất khi xe bị che khuất → đếm trùng lặp

### Thuật toán đang dùng
**ByteTrack** (tích hợp trong Ultralytics `bytetrack.yaml`)
- IoU matching + Kalman filter dự đoán vị trí tiếp theo
- Không dùng appearance feature → chạy được trên CPU
- `max_hist=20` (lịch sử 20 frame để tính tốc độ)
- Logic đếm: `ids_old` set — chỉ đếm xe có ID chưa gặp trong chu kỳ 30s

### Data
> Không cần train — ByteTrack là thuật toán rule-based (IoU + Kalman).

### Metric đánh giá
| Metric | Mô tả | Baseline (Centroid) | ByteTrack |
|---|---|---|---|
| **MOTA** | Multi-Object Tracking Accuracy = 1-(FP+FN+IDSW)/GT | Thấp | Cao |
| **IDF1** | ID F1 Score — ổn định ID qua frame | Thấp | Cao |
| **ID Switch (IDSW)** | Số lần xe bị đổi ID | Nhiều | Ít |
| **Đếm sai số** | \|count_hệthống − count_tay\| | Cao | Thấp |

### Cách đo thực tế
1. Gán nhãn ground truth ID xe trên video ngắn bằng CVAT
2. Chạy ByteTrack → tính MOTA, IDF1 bằng `py-motmetrics`
3. So sánh với Centroid Tracking baseline trên cùng video

---

## Module 3 — Speed Estimation (Ước tính tốc độ)

### Bài toán
Ước tính tốc độ thực tế (km/h) của từng xe từ video camera cố định, không dùng sensor vật lý.

### Baseline
**Không có baseline tự động** — phương pháp thủ công là radar gun hoặc GPS tracker.
- Điểm yếu baseline: cần thiết bị đắt tiền, không scale cho nhiều camera

### Thuật toán đang dùng
**Pixel Displacement × Calibration Factor** (Ultralytics `solutions.SpeedEstimator`)
- Theo dõi displacement tâm bbox qua `max_hist=20` frame
- `speed (km/h) = (pixel_displacement / frames) × FPS × meter_per_pixel × 3.6`
- Tham số: `meter_per_pixel=0.06` (1 pixel ≈ 6cm, cần calibrate riêng từng camera)

### Data
> Không cần train — cần calibrate đúng `meter_per_pixel` cho từng camera.

**Cách calibrate:**
1. Chọn 2 điểm có khoảng cách thực đã biết (vạch đường, cột đèn)
2. Đo pixel distance giữa 2 điểm trong frame
3. `meter_per_pixel = khoảng_cách_thực_m / số_pixel`

### Metric đánh giá
| Metric | Mô tả | Ghi Chú |
|---|---|---|
| **MAE (km/h)** | Sai số tuyệt đối trung bình vs tốc độ thực | Cần GPS tracker hoặc radar làm reference |
| **RMSE (km/h)** | Root Mean Square Error | Nhạy hơn với sai số lớn |
| **Accuracy ±5 km/h** | % xe có sai số trong ngưỡng ±5 km/h | Ngưỡng chấp nhận được thực tế |

### Cách đo thực tế
- Dùng xe có GPS tracker chạy qua vùng camera → so sánh tốc độ GPS vs hệ thống
- Hoặc: video dashcam có HUD hiển thị speed làm ground truth

---

## Module 4 — Helmet Detection (Phát hiện không đội mũ bảo hiểm)

### Bài toán
Phân loại xe máy có người lái đội mũ bảo hiểm hay không, từ ảnh crop vùng đầu người ngồi xe.

### Baseline
**HOG + SVM Classifier**
- Trích đặc trưng HOG từ crop vùng đầu → SVM 2-class (helmet / no_helmet)
- Điểm yếu: không chịu được góc nghiêng, ánh sáng yếu, mũ màu tối

### Thuật toán đang dùng
**YOLOv8 fine-tuned** (`helmet_model.pt`, class `3 = no_helmet`)
- Crop nửa trên bbox xe máy (vùng đầu người)
- Inference → kiểm tra có class `3` không
- Mỗi xe chỉ check 1 lần/chu kỳ (`checked_ids` set)

### Data
| Dataset | Nguồn | Ghi Chú |
|---|---|---|
| **Dataset riêng** | Roboflow (đã train) | Xe máy VN có/không mũ |
| Helmet Detection (Roboflow) | Tìm "helmet motorbike vietnam" | Bổ sung thêm nếu cần |
| **Tự thu thập** | Crop từ video project | Phù hợp nhất với góc camera thực |

### Metric đánh giá
| Metric | Baseline (HOG+SVM) | helmet_model.pt |
|---|---|---|
| **mAP@50 (class no_helmet)** | ~50–60% | ~80%+ |
| **Precision** | Thấp | ~85% |
| **Recall** | Thấp | ~80% |
| **F1-Score** | Thấp | ~82% |

### Cách đo thực tế
1. Crop ~200 ảnh từ video project (100 có mũ, 100 không mũ), gán nhãn tay
2. Chạy `helmet_model.pt` → tính Precision/Recall/F1
3. So sánh với HOG+SVM trên cùng tập ảnh

---

## Module 5 — Red Light Violation (Phát hiện vượt đèn đỏ)

### Bài toán
Phát hiện xe vượt đèn đỏ: xác định đèn đang đỏ và xe có đi qua vạch dừng khi đèn đỏ không.

### Baseline
**Quan sát thủ công**
- Người trực camera nhìn và ghi chép khi thấy xe vượt đèn
- Điểm yếu: bỏ sót khi mất tập trung, không lưu bằng chứng tự động

### Thuật toán đang dùng
**BGR Pixel Sampling + Stop Line Geometry**
```
Bước 1: Đọc màu tại tọa độ đèn tín hiệu (light_pixel = (x, y))
         is_red = (R > 150) AND (G < 80) AND (B < 80)

Bước 2: Nếu is_red = True:
         → Kiểm tra tâm bbox xe có qua stop_line_y không
         → Xe chưa có trong crossed_ids → vi phạm, thêm vào set
```
- Rule-based, không cần model
- Cần config `light_pixel` và `stop_line_y` riêng cho từng camera

### Data
> Không cần train — rule-based hoàn toàn.

### Metric đánh giá
| Metric | Mô tả | Ghi Chú |
|---|---|---|
| **Precision** | Cảnh báo đúng / tổng cảnh báo | Tránh false alarm |
| **Recall** | Xe vượt bị bắt / tổng xe vượt thực | Không bỏ sót |
| **F1-Score** | Tổng hợp | |
| **False Positive Rate** | Tỉ lệ cảnh báo sai | Quan trọng với hệ thống xử phạt |

### Cách đo thực tế
1. Video có cảnh xe vượt đèn đỏ rõ ràng, gán nhãn tay từng xe vi phạm
2. Chạy detector → so sánh với ground truth

### Hạn chế
- Pixel sampling có thể nhầm vật đỏ khác trong frame với đèn đỏ
- Cần config riêng từng camera (tọa độ đèn/vạch khác nhau)

---

## Module 6 — License Plate Detection (Phát hiện vị trí biển số)

### Bài toán
Xác định bounding box của biển số xe trong ảnh crop từ xe đã detect, chuẩn bị crop cho OCR.

### Baseline
**Contour Detection trên Threshold**
- Grayscale → threshold → findContours → lọc contour theo tỉ lệ chiều dài/rộng
- Điểm yếu: nhạy sáng, nhầm với vật hình chữ nhật khác

### Thuật toán đang dùng
**YOLOv8n fine-tuned** (`plate_model.pt`) — **CHƯA CÓ MODEL**
- Crop phần dưới 1/3 bbox xe (vị trí biển số)
- YOLO detect → lấy bbox biển số → crop sang OCR

### Data
| Dataset | Nguồn | Số Lượng | Ghi Chú |
|---|---|---|---|
| **Vietnam License Plate** | Roboflow (vietnam-license-plate-h8t3n) | ~2,000 ảnh | Annotation YOLO sẵn |
| **Viet Nam OCR Plate** | Roboflow (viet-nam-ocr-plate) | ~1,500 ảnh | Crop biển số sẵn |
| **Vietnamese LP Kaggle** | kaggle: duydieunguyen/licenseplates | ~3,000 ảnh | Đa dạng điều kiện |
| **Tự thu thập** | Crop từ video project | ~500 ảnh | Ưu tiên — đúng góc camera |

### Metric đánh giá
| Metric | Baseline (Contour) | YOLOv8n fine-tuned |
|---|---|---|
| **mAP@50** | ~40–50% | >85% (target) |
| **Precision** | Thấp | ~88% |
| **Recall** | Trung bình | ~85% |

### Colab Workflow
```python
# 1. Download dataset từ Roboflow
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_KEY")
dataset = rf.workspace().project("vietnam-license-plate-h8t3n").version(1).download("yolov8")

# 2. Train YOLOv8n
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="data.yaml", epochs=50, imgsz=640, device="cuda")

# 3. Validate
model.val()

# 4. Export → copy plate_model.pt về project, điền PLATE_MODEL_PATH vào .env
```

---

## Module 7 — Plate OCR (Đọc chữ trên biển số)

### Bài toán
Nhận dạng chuỗi ký tự biển số xe Việt Nam từ ảnh crop — ảnh thường mờ, góc nghiêng, ánh sáng không đều.

### Baseline
**Template Matching + Regex**
- So khớp từng ký tự với ảnh mẫu A-Z, 0-9
- Validate bằng regex: `\d{2}[A-Z]\d?[-.]?\d{4,5}`
- Điểm yếu: không chịu được biến dạng, góc nghiêng, font khác nhau

### Thuật toán đang dùng
**PaddleOCR** (pretrained, `lang='en'`, `use_angle_cls=True`)
- Pipeline: text detection → angle correction → text recognition
- Lấy text có confidence cao nhất
- Validate lại bằng regex biển số VN

### Data
> Pretrained — **không cần train lại**.
> Fine-tune nếu accuracy thấp: dùng dataset biển số VN từ Roboflow.

### Metric đánh giá
| Metric | Baseline (Template Match) | PaddleOCR |
|---|---|---|
| **Plate Accuracy** | ~40–50% | ~80–90% |
| **Character Accuracy (CAR)** | ~60% | ~90%+ |
| **Inference Time** | ~5ms | ~50–100ms |
| **Regex Match Rate** | Thấp | ~75% |

### Cách đo thực tế
1. Chuẩn bị ~200 ảnh crop biển số đã biết text đúng
2. Chạy PaddleOCR → so sánh output với ground truth
3. Tính Plate Accuracy và CAR
4. So sánh với Template Matching trên cùng tập

---

## Module 8 — Wrong Way Detection (Phát hiện đi ngược chiều)

### Bài toán
Phát hiện xe di chuyển ngược chiều so với luồng giao thông quy định.

### Baseline
**Quan sát thủ công**
- Người trực camera nhận biết xe đi ngược chiều
- Điểm yếu: bỏ sót khi đông xe, không ghi lại tự động

### Thuật toán đang dùng
**Direction Vector + Dot Product** (rule-based)
```
1. Lưu lịch sử tâm bbox qua min_frames=8 frame (deque)
2. Tính vector: dx = cx[-1] - cx[0], dy = cy[-1] - cy[0]
3. dot = dx*vdx + dy*vdy  (valid_direction = (vdx, vdy))
4. dot > 0 → cùng chiều → OK
   dot <= 0 → ngược chiều → vi phạm
5. Bỏ qua xe đứng yên (magnitude < 5 pixel)
```
- Cần config `valid_direction` cho từng đường trong `config.py`

### Data
> Không cần train — rule-based hoàn toàn.

### Metric đánh giá
| Metric | Mô tả | Ghi Chú |
|---|---|---|
| **Precision** | Cảnh báo đúng / tổng cảnh báo | Tránh false alarm |
| **Recall** | Xe ngược chiều bị phát hiện / tổng xe ngược thực | |
| **F1-Score** | Tổng hợp | |
| **Latency** | Số frame cần trước khi phát hiện | Hiện tại: 8 frames (~0.4s ở 20FPS) |

### Hạn chế
- Cần đủ 8 frame lịch sử trước khi phán đoán
- Xe quay đầu có thể bị nhầm là ngược chiều
- Chưa handle trường hợp giao lộ (rẽ ngang)

---

## Tóm Tắt 8 Module

| # | Module | Phương Pháp | Cần Train? | Trạng Thái |
|---|---|---|---|---|
| 1 | Vehicle Detection | YOLOv8s (COCO pretrained) | Không | ✅ Hoạt động |
| 2 | Vehicle Tracking | ByteTrack (IoU + Kalman) | Không | ✅ Hoạt động |
| 3 | Speed Estimation | Pixel displacement × calibration | Không | ✅ Cần calibrate meter_per_pixel |
| 4 | Helmet Detection | YOLOv8 fine-tuned | Đã train | ✅ Hoạt động |
| 5 | Red Light | BGR pixel sampling + stop line | Không | ✅ Cần config tọa độ |
| 6 | Plate Detection | YOLOv8n fine-tuned | **Cần train Colab** | ❌ Chưa có model |
| 7 | Plate OCR | PaddleOCR pretrained | Không | ✅ Cần cài thư viện |
| 8 | Wrong Way | Direction vector + dot product | Không | ✅ Cần config valid_direction |

---

## Dataset Có Label Sẵn Để Test Độ Chính Xác

> Phân loại rõ: module nào có thể **test ngay** trên dataset công khai có label, module nào phải **tự label tay**.

---

### ✅ Module 1 — Vehicle Detection — CÓ dataset label sẵn

| Dataset | Link | Số lượng | Label | Dùng để đo |
|---|---|---|---|---|
| **COCO 2017 val** | https://cocodataset.org | 5,000 ảnh | bbox + class (car, motorbike, truck, bus) | mAP@50, mAP@50:95 |
| **UA-DETRAC test** | https://detrac-db.rit.albany.edu | 60K frame, 10K xe | bbox từng frame | Precision, Recall |
| **Vietnam Vehicle Detection (Roboflow)** | Tìm trên Roboflow Universe | ~1,000–3,000 ảnh | bbox YOLO sẵn, đã split train/val/test | mAP@50 điều kiện VN |

**Cách dùng ngay:**
```python
# Test trên COCO val — chạy trên Colab
from ultralytics import YOLO
model = YOLO("yolov8s.pt")
metrics = model.val(data="coco.yaml", split="val")
print(metrics.box.map50)   # mAP@50
```

---

### ✅ Module 2 — Vehicle Tracking — CÓ dataset label sẵn

| Dataset | Link | Số lượng | Label | Dùng để đo |
|---|---|---|---|---|
| **MOT17** | https://motchallenge.net/data/MOT17 | 14 video, 11K frame | Track ID từng xe/người | MOTA, IDF1, IDSW |
| **MOT20** | https://motchallenge.net/data/MOT20 | 8 video, đông đúc | Track ID | MOTA cao hơn vì đông |
| **UA-DETRAC** | https://detrac-db.rit.albany.edu | 100 video camera cố định | Track ID + bbox | Gần nhất với camera giao thông |

**Lưu ý:** MOT17/MOT20 chủ yếu là người đi bộ — UA-DETRAC phù hợp hơn vì là xe cộ camera cố định.

**Cách dùng:**
```bash
# Cài py-motmetrics rồi chạy eval
pip install motmetrics
python -m motmetrics.apps.eval_motchallenge groundtruth/ predictions/
```

---

### ❌ Module 3 — Speed Estimation — KHÔNG có dataset label sẵn phù hợp

| Lý do | Giải thích |
|---|---|
| Không có dataset VN | Các dataset tốc độ quốc tế không match điều kiện camera của project |
| NVIDIA AI City Challenge | Có track ước tính tốc độ nhưng cần đăng ký, không public freely |

**Giải pháp thay thế cho luận văn:**
- Dùng **video dashcam YouTube** có hiển thị tốc độ GPS trên HUD (speedometer overlay)
- Ghi màn hình, crop vùng dashboard → có ground truth tốc độ từng giây
- So sánh với tốc độ hệ thống tính được → tính MAE, RMSE

---

### ✅ Module 4 — Helmet Detection — CÓ dataset label sẵn

| Dataset | Link Roboflow | Số lượng | Label | Split sẵn |
|---|---|---|---|---|
| **Motorcycle Helmet Detection** | roboflow: `motorcycle-helmet-detection` | ~3,000 ảnh | helmet / no_helmet bbox | ✅ train/val/test |
| **Helmet Detection Vietnam** | Tìm "helmet vietnam motorbike" trên Roboflow | ~1,500 ảnh | helmet / no_helmet | ✅ |
| **Safety Helmet Detection** | roboflow: `hard-hat-workers` | ~7,000 ảnh | hardhat / no_hardhat | ⚠️ Mũ công trình, không phải mũ xe máy |

**Cách dùng ngay trên Colab:**
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_KEY")
# Download test split
project = rf.workspace().project("motorcycle-helmet-detection")
dataset = project.version(1).download("yolov8")
# Chạy val trên test split
model = YOLO("helmet_model.pt")
metrics = model.val(data=f"{dataset.location}/data.yaml", split="test")
```

---

### ❌ Module 5 — Red Light Violation — KHÔNG có dataset label sẵn

| Lý do | Giải thích |
|---|---|
| Đặc thù cao | Cần video có đèn tín hiệu + xe vượt đèn — rất hiếm trên public dataset |
| Rule-based | Module này không cần train, chỉ cần đánh giá accuracy → phải tự label |

**Giải pháp:**
- Tìm video YouTube camera giao thông Hà Nội có cảnh xe vượt đèn đỏ rõ ràng
- Xem lại từng frame, gán nhãn tay (xe A vượt đèn ở giây thứ X)
- Chỉ cần ~20–30 sự kiện vi phạm là đủ để tính Precision/Recall

---

### ✅ Module 6 — Plate Detection — CÓ dataset label sẵn

| Dataset | Link | Số lượng | Label | Split sẵn |
|---|---|---|---|---|
| **Vietnam License Plate** | roboflow: `vietnam-license-plate-h8t3n` | ~2,000 ảnh | bbox biển số (YOLO format) | ✅ train/val/test |
| **Vietnamese License Plate Detection** | Tìm "vietnam license plate" trên Roboflow | ~1,500 ảnh | bbox | ✅ |
| **Vietnamese LP Kaggle** | kaggle: `duydieunguyen/licenseplates` | ~3,000 ảnh | bbox | ⚠️ Cần tự split |

**Cách dùng ngay trên Colab:**
```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_KEY")
dataset = rf.workspace().project("vietnam-license-plate-h8t3n").version(1).download("yolov8")
# Train
model = YOLO("yolov8n.pt")
model.train(data=f"{dataset.location}/data.yaml", epochs=50, imgsz=640)
# Val trên test split → có mAP ngay
model.val(split="test")
```

---

### ✅ Module 7 — Plate OCR — CÓ dataset label sẵn

| Dataset | Link | Số lượng | Label | Split sẵn |
|---|---|---|---|---|
| **Viet Nam OCR Plate** | roboflow: `viet-nam-ocr-plate` | ~1,500 ảnh crop | **Text biển số đúng** (ground truth OCR) | ✅ |
| **LP Recognition VN (Kaggle)** | Tìm "vietnam license plate recognition" | ~2,000 ảnh | Text label | ⚠️ Cần kiểm tra |

**Cách dùng ngay:**
```python
# Download test split từ Roboflow
# Với mỗi ảnh: chạy PaddleOCR → so sánh với text label → tính accuracy

from paddleocr import PaddleOCR
import os, json

ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
correct = 0
total = 0

for img_path, gt_text in test_samples:
    result = ocr.ocr(img_path, cls=True)
    pred_text = result[0][0][1][0].replace(" ", "").upper() if result[0] else ""
    if pred_text == gt_text:
        correct += 1
    total += 1

print(f"Plate Accuracy: {correct/total*100:.1f}%")
```

---

### ❌ Module 8 — Wrong Way Detection — KHÔNG có dataset label sẵn

| Lý do | Giải thích |
|---|---|
| Rất hiếm | Xe đi ngược chiều ít xảy ra → ít video có label |
| Đặc thù VN | Dataset quốc tế không phù hợp điều kiện đường VN |

**Giải pháp:**
- Tìm video YouTube "xe đi ngược chiều Hà Nội" → clip có xe rõ ràng đi ngược
- Gán nhãn tay frame nào có xe ngược chiều
- Chỉ cần ~10–15 sự kiện là đủ để tính Precision/Recall cho luận văn

---

## Tổng Hợp Cuối — Nguồn Dataset Test

| # | Module | Có Dataset Label Sẵn? | Nguồn | Phải Tự Label? |
|---|---|---|---|---|
| 1 | Vehicle Detection | ✅ Có ngay | COCO val2017, UA-DETRAC, Roboflow | Không |
| 2 | Vehicle Tracking | ✅ Có ngay | MOT17, UA-DETRAC | Không |
| 3 | Speed Estimation | ❌ Không có | — | ✅ Dùng dashcam video có HUD |
| 4 | Helmet Detection | ✅ Có ngay | Roboflow motorcycle-helmet | Không |
| 5 | Red Light | ❌ Không có | — | ✅ Label tay ~20–30 clip |
| 6 | Plate Detection | ✅ Có ngay | Roboflow vietnam-license-plate | Không |
| 7 | Plate OCR | ✅ Có ngay | Roboflow viet-nam-ocr-plate | Không |
| 8 | Wrong Way | ❌ Không có | — | ✅ Label tay ~10–15 clip |

> **Ưu tiên cho luận văn:** Tập trung đo Module 1, 4, 6, 7 vì có dataset sẵn → số liệu đáng tin cậy hơn.
> Module 3, 5, 8 dùng kết quả demo thực tế + gán nhãn tay nhỏ là đủ.
