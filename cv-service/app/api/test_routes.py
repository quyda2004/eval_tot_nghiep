import asyncio
import base64
import os
import numpy as np
import cv2
from fastapi import APIRouter, File, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse

test_router = APIRouter(prefix="/test", tags=["Module Test"])


# ── Video streaming (không cần upload) ───────────────────────────────────────

@test_router.get("/videos", summary="Danh sách video test")
async def list_videos():
    from app.core.config import VIDEO_FILES
    result = []
    for path in VIDEO_FILES:
        name     = os.path.splitext(os.path.basename(path))[0]
        filename = os.path.basename(path)
        result.append({
            "name":     name,
            "filename": filename,
            "exists":   os.path.exists(path),
            "url":      f"/api/v1/test/video/{filename}",
        })
    return JSONResponse({"videos": result})


@test_router.get("/video/{filename:path}", summary="Stream video test trực tiếp")
async def stream_video(filename: str):
    from app.core.config import VIDEO_DIR
    path = os.path.join(VIDEO_DIR, filename)
    if not os.path.exists(path):
        return JSONResponse({"error": f"Không tìm thấy: {filename}"}, status_code=404)
    return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})


# ── Model cache (load một lần, tái dùng) ─────────────────────────────────────

_model_cache: dict = {}


def _get_yolo(path: str):
    if path not in _model_cache:
        from ultralytics import YOLO
        _model_cache[path] = YOLO(path)
    return _model_cache[path]


def _decode_image(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _encode_b64(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


# COCO class IDs cho xe
_VEHICLE_CLS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
_COLORS = {
    "car":        (220,  60,  60),
    "motorcycle": ( 60,  60, 220),
    "bus":        ( 60, 200,  60),
    "truck":      ( 60, 200, 220),
}

# Direction map cho wrong-way
_DIR_MAP = {
    "down":  ( 0,  1),
    "up":    ( 0, -1),
    "right": ( 1,  0),
    "left":  (-1,  0),
}


# ── 1. Vehicle Detection ──────────────────────────────────────────────────────

@test_router.post("/vehicle", summary="Test phát hiện xe (YOLOv8s)")
async def test_vehicle(file: UploadFile = File(...)):
    """
    Upload 1 ảnh → detect xe (car, motorcycle, bus, truck) → trả về ảnh annotated + JSON.
    Model: yolov8s.pt pretrained COCO — không cần train thêm.
    """
    from app.core.config import MODEL_PATH

    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        return JSONResponse(
            {"error": f"Model không tồn tại: {MODEL_PATH}. Kiểm tra MODEL_PATH trong .env"},
            status_code=503,
        )

    raw   = await file.read()
    frame = _decode_image(raw)
    if frame is None:
        return JSONResponse({"error": "Không đọc được ảnh — dùng JPG/PNG"}, status_code=400)

    model   = await asyncio.to_thread(_get_yolo, MODEL_PATH)
    results = await asyncio.to_thread(
        lambda: model(frame, verbose=False, classes=list(_VEHICLE_CLS.keys()))
    )

    annotated  = frame.copy()
    detections = []

    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            cls_id   = int(box.cls[0])
            cls_name = _VEHICLE_CLS.get(cls_id, str(cls_id))
            conf     = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = _COLORS.get(cls_name, (200, 200, 200))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated, f"{cls_name} {conf:.2f}",
                (x1, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )
            detections.append({
                "class": cls_name,
                "conf":  round(conf, 3),
                "box":   [x1, y1, x2, y2],
            })

    count = {v: sum(1 for d in detections if d["class"] == v) for v in _VEHICLE_CLS.values()}
    return JSONResponse({
        "total":      len(detections),
        "count":      count,
        "detections": detections,
        "image_b64":  _encode_b64(annotated),
    })


# ── 2. Helmet Detection ───────────────────────────────────────────────────────

@test_router.post("/helmet", summary="Test phát hiện không đội mũ bảo hiểm")
async def test_helmet(file: UploadFile = File(...)):
    """
    Upload 1 ảnh → tìm xe máy → crop nửa trên → detect mũ bảo hiểm.
    Class 3 = no_helmet. Model: helmet_model.pt (đã train sẵn).
    """
    from app.core.config import MODEL_PATH, HELMET_MODEL_PATH

    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        return JSONResponse({"error": f"Vehicle model không có: {MODEL_PATH}"}, status_code=503)
    if not HELMET_MODEL_PATH or not os.path.exists(HELMET_MODEL_PATH):
        return JSONResponse(
            {"error": f"Helmet model không có: {HELMET_MODEL_PATH}. Kiểm tra HELMET_MODEL_PATH trong .env"},
            status_code=503,
        )

    raw   = await file.read()
    frame = _decode_image(raw)
    if frame is None:
        return JSONResponse({"error": "Không đọc được ảnh"}, status_code=400)

    vehicle_model = await asyncio.to_thread(_get_yolo, MODEL_PATH)
    helmet_model  = await asyncio.to_thread(_get_yolo, HELMET_MODEL_PATH)

    # Bước 1: tìm xe máy (class 3 trong COCO)
    v_res = await asyncio.to_thread(
        lambda: vehicle_model(frame, verbose=False, classes=[3])
    )

    annotated  = frame.copy()
    h, w       = frame.shape[:2]
    no_helmet  = 0
    has_helmet = 0
    details    = []

    for r in v_res:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            moto_conf = float(box.conf[0])

            # Bước 2: crop nửa trên xe máy (vùng đầu người lái)
            y2_crop = y1 + (y2 - y1) // 2
            crop    = frame[max(0, y1):min(h, y2_crop), max(0, x1):min(w, x2)]
            if crop.size == 0:
                continue

            h_res = await asyncio.to_thread(
                lambda c=crop: helmet_model(c, verbose=False)
            )

            found_no_helmet = False
            for hr in h_res:
                if hr.boxes is None or len(hr.boxes) == 0:
                    continue
                cls_arr = hr.boxes.cls.cpu().numpy().astype(int)
                if 3 in cls_arr:           # 3 = no_helmet
                    found_no_helmet = True
                break

            if found_no_helmet:
                no_helmet += 1
                color = (0, 0, 255)
                label = f"NO HELMET ({moto_conf:.2f})"
            else:
                has_helmet += 1
                color = (0, 210, 0)
                label = f"HELMET OK ({moto_conf:.2f})"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.line(annotated, (x1, y2_crop), (x2, y2_crop), (100, 100, 100), 1)
            details.append({"no_helmet": found_no_helmet, "box": [x1, y1, x2, y2]})

    return JSONResponse({
        "no_helmet":        no_helmet,
        "has_helmet":       has_helmet,
        "total_motorcycle": no_helmet + has_helmet,
        "details":          details,
        "image_b64":        _encode_b64(annotated),
    })


# ── 3. Red Light Detection ────────────────────────────────────────────────────

@test_router.post("/redlight", summary="Test phát hiện đèn đỏ (pixel sampling)")
async def test_redlight(
    file:    UploadFile = File(...),
    pixel_x: int        = Form(...),
    pixel_y: int        = Form(...),
):
    """
    Upload ảnh + tọa độ (x,y) vị trí đèn tín hiệu → kiểm tra màu đỏ.
    Không cần model — dùng pixel sampling BGR: R>150 AND G<80 AND B<80.
    """
    raw   = await file.read()
    frame = _decode_image(raw)
    if frame is None:
        return JSONResponse({"error": "Không đọc được ảnh"}, status_code=400)

    fh, fw = frame.shape[:2]
    if not (0 <= pixel_x < fw and 0 <= pixel_y < fh):
        return JSONResponse(
            {"error": f"Pixel ({pixel_x},{pixel_y}) ngoài ảnh ({fw}×{fh})"},
            status_code=400,
        )

    y1, y2 = max(0, pixel_y - 2), min(fh, pixel_y + 3)
    x1, x2 = max(0, pixel_x - 2), min(fw, pixel_x + 3)
    region  = frame[y1:y2, x1:x2].astype(np.float32)

    b_val = float(region[:, :, 0].mean())
    g_val = float(region[:, :, 1].mean())
    r_val = float(region[:, :, 2].mean())
    is_red = r_val > 150 and g_val < 80 and b_val < 80

    annotated = frame.copy()
    color     = (0, 0, 255) if is_red else (0, 210, 0)
    label     = "DEN DO" if is_red else "KHONG DO"

    cv2.circle(annotated, (pixel_x, pixel_y), 14, color, 3)
    cv2.circle(annotated, (pixel_x, pixel_y),  3, color, -1)
    cv2.putText(
        annotated,
        f"{label}  R={r_val:.0f} G={g_val:.0f} B={b_val:.0f}",
        (max(0, pixel_x - 90), max(20, pixel_y - 20)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
    )

    return JSONResponse({
        "is_red":    is_red,
        "pixel":     {"x": pixel_x, "y": pixel_y},
        "rgb":       {"r": round(r_val, 1), "g": round(g_val, 1), "b": round(b_val, 1)},
        "threshold": {"r_min": 150, "g_max": 80, "b_max": 80},
        "image_b64": _encode_b64(annotated),
    })


# ── 4. Wrong Way Detection ────────────────────────────────────────────────────

@test_router.post("/wrongway", summary="Test phát hiện xe đi ngược chiều")
async def test_wrongway(
    frame1:    UploadFile = File(...),
    frame2:    UploadFile = File(...),
    direction: str        = Form("down"),
):
    """
    Upload 2 frame liên tiếp + chiều hợp lệ → detect xe ở cả 2 frame →
    match theo nearest-center → tính vector di chuyển → kiểm tra ngược chiều.
    Không cần model riêng — dùng YOLOv8s + dot-product.
    """
    from app.core.config import MODEL_PATH

    if not MODEL_PATH or not os.path.exists(MODEL_PATH):
        return JSONResponse({"error": f"Model không có: {MODEL_PATH}"}, status_code=503)

    valid_dir = _DIR_MAP.get(direction, (0, 1))

    raw1 = await frame1.read()
    raw2 = await frame2.read()
    img1 = _decode_image(raw1)
    img2 = _decode_image(raw2)
    if img1 is None or img2 is None:
        return JSONResponse({"error": "Không đọc được ảnh"}, status_code=400)

    model = await asyncio.to_thread(_get_yolo, MODEL_PATH)

    res1 = await asyncio.to_thread(
        lambda: model(img1, verbose=False, classes=list(_VEHICLE_CLS.keys()))
    )
    res2 = await asyncio.to_thread(
        lambda: model(img2, verbose=False, classes=list(_VEHICLE_CLS.keys()))
    )

    def extract_centers(results):
        out = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                out.append((cx, cy, x1, y1, x2, y2))
        return out

    centers1 = extract_centers(res1)
    centers2 = extract_centers(res2)

    annotated   = img2.copy()
    wrong_count = 0
    ok_count    = 0
    details     = []
    vdx, vdy    = valid_dir

    for cx2, cy2, bx1, by1, bx2, by2 in centers2:
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (100, 100, 100), 1)

        if not centers1:
            details.append({"status": "no_match", "dx": 0, "dy": 0})
            continue

        # Nearest center match
        best = min(centers1, key=lambda c: (cx2 - c[0]) ** 2 + (cy2 - c[1]) ** 2)
        cx1, cy1 = best[0], best[1]

        dx  = cx2 - cx1
        dy  = cy2 - cy1
        mag = (dx ** 2 + dy ** 2) ** 0.5

        dot      = dx * vdx + dy * vdy
        is_valid = mag < 5 or dot > 0

        if is_valid:
            ok_count += 1
            color = (0, 210, 0)
            label = "OK"
        else:
            wrong_count += 1
            color = (0, 0, 255)
            label = "NGUOC CHIEU"

        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), color, 2)
        cv2.putText(annotated, label, (bx1, max(by1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        if mag >= 5:
            # Vẽ mũi tên từ vị trí frame1 → frame2
            cv2.arrowedLine(annotated, (cx1, cy1), (cx2, cy2), color, 2, tipLength=0.35)

        details.append({
            "status": "ok" if is_valid else "wrong_way",
            "dx": dx,
            "dy": dy,
            "dot": round(dot, 2),
        })

    dir_labels = {"down": "↓ xuống", "up": "↑ lên", "right": "→ phải", "left": "← trái"}
    return JSONResponse({
        "valid_direction":        direction,
        "valid_direction_label":  dir_labels.get(direction, direction),
        "valid_direction_vector": list(valid_dir),
        "ok_count":               ok_count,
        "wrong_count":            wrong_count,
        "details":                details,
        "image_b64":              _encode_b64(annotated),
    })
