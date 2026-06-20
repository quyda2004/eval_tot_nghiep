from abc import abstractmethod
import cvzone
import cv2
import os
import numpy as np
from datetime import datetime

from app.modules.vehicle.detector   import VehicleDetector
from app.modules.helmet.detector    import HelmetDetector
from app.modules.red_light.detector import RedLightDetector
from app.modules.plate.detector     import PlateDetector
from app.modules.ocr.reader         import PlateOCR
from app.modules.wrong_way.detector import WrongWayDetector
from app.core.config import settings_metric_transport

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class AnalyzeOnRoadBase:
    """Pipeline xử lý video: đọc frame → gọi từng module → draw → update 30s."""

    def __init__(
        self,
        path_video: str,
        meter_per_pixel: float = 0.06,
        model_path: str = settings_metric_transport.MODELS_PATH,
        time_step: int = 30,
        is_draw: bool = True,
        device: str = settings_metric_transport.DEVICE,
        iou: float = 0.3,
        conf: float = 0.2,
        show: bool = False,
        region: np.ndarray = np.array([[50,400],[50,265],[370,130],[540,130],[490,400]]),
        speed_limit_car: int = 50,
        speed_limit_motor: int = 40,
        traffic_light_pixel=None,
        stop_line_y=None,
        helmet_model_path=None,
        plate_model_path=None,
        valid_direction=None,
    ):
        self.path_video = path_video
        self.name       = os.path.splitext(os.path.basename(path_video))[0]
        self.show       = show
        self.is_draw    = is_draw
        self.time_step  = time_step

        # ROI
        self.region      = region
        self.region_pts  = region.reshape((-1, 1, 2))
        self.region_bbox = cv2.boundingRect(self.region_pts)
        self.roi_y_start = 130
        self.roi_x_start = 50

        # Timing
        self.time_pre        = datetime.now()
        self.time_pre_for_fps = datetime.now()
        self.delta_time      = 0

        # Frame buffers
        self.frame_output  = None
        self.frame_predict = None

        # Display values (cập nhật mỗi 30s)
        self.count_car_display       = 0
        self.count_motor_display     = 0
        self.speed_car_display       = 0
        self.speed_motor_display     = 0
        self.count_violation_display = 0
        self.count_red_light_display = 0
        self.count_no_helmet_display = 0
        self.count_wrong_way_display = 0
        self.violation_ids_display   = []
        self.red_light_ids_display   = []
        self.no_helmet_ids_display   = []
        self.plate_numbers_display   = []

        # Draw config
        self.font           = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale     = 0.5
        self.font_thickness = 1

        # ── Khởi tạo các module ───────────────────────────────────────────────

        # Module 1: Vehicle detect + track + speed + violation tốc độ
        self.vehicle = VehicleDetector(
            model_path=model_path,
            meter_per_pixel=meter_per_pixel,
            device=device,
            iou=iou,
            conf=conf,
            speed_limit_car=speed_limit_car,
            speed_limit_motor=speed_limit_motor,
        )
        print(f"[{self.name}] Vehicle module: ON  ({model_path})")

        # Module 2: Helmet detection
        self.helmet = HelmetDetector(model_path=helmet_model_path)

        # Module 3: Red light detection
        self.red_light = RedLightDetector(
            light_pixel=traffic_light_pixel,
            stop_line_y=stop_line_y,
        )
        if not self.red_light.is_configured():
            print(f"[{self.name}] Red light module: OFF  (chưa có traffic_light_pixel)")

        # Module 4: License plate detection
        self.plate = PlateDetector(model_path=plate_model_path)

        # Module 5: OCR biển số
        self.ocr = PlateOCR()

        # Module 6: Wrong-way detection
        self.wrong_way = WrongWayDetector(valid_direction=valid_direction)
        if not self.wrong_way.is_configured():
            print(f"[{self.name}] Wrong-way module: OFF  (chưa có valid_direction)")

        # Buffer biển số trong chu kỳ
        self._plate_buffer: list = []

    @abstractmethod
    def update_for_frame(self):
        pass

    @abstractmethod
    def update_for_vehicle(self):
        pass

    # ── Xử lý từng frame ──────────────────────────────────────────────────────

    def process_single_frame(self, frame_input: np.ndarray):
        try:
            self.frame_output  = frame_input
            self.frame_predict = self.frame_output[self.roi_y_start:, self.roi_x_start:]

            # Module 1: detect + track + speed + violation tốc độ
            self.vehicle.process(self.frame_predict.copy())
            ids     = self.vehicle.ids
            boxes   = self.vehicle.boxes
            classes = self.vehicle.classes

            # Module 3: đèn đỏ
            is_red = self.red_light.is_red(frame_input)
            self.red_light.check_violations(ids, boxes, self.roi_y_start, is_red)

            # Module 2: helmet
            if self.helmet.is_available() and ids is not None and len(ids) > 0:
                motor_mask = (classes == 1)
                self.helmet.detect(self.frame_predict, boxes[motor_mask], ids[motor_mask])

            # Module 4 + 5: biển số + OCR (chỉ khi có model)
            if self.plate.is_available() and ids is not None and len(ids) > 0:
                plate_crops = self.plate.detect(self.frame_predict, boxes)
                for crop, _ in plate_crops:
                    text = self.ocr.read(crop)
                    if text:
                        self._plate_buffer.append(text)

            # Module 6: wrong-way
            self.wrong_way.update(ids, boxes)

            # Vẽ lên frame
            if self.is_draw:
                self.draw_info_to_frame_output()

            # Chu kỳ 30s
            self.update_data()

        except Exception as e:
            print(f"[{self.name}] Lỗi xử lý frame: {e}")

    # ── Chu kỳ 30 giây ────────────────────────────────────────────────────────

    def update_data(self):
        self.update_for_frame()
        time_now = datetime.now()
        self.delta_time = (time_now - self.time_pre).total_seconds()

        if self.delta_time >= self.time_step:
            self.time_pre = time_now

            v = self.vehicle.get_batch_result()
            r = self.red_light.get_batch_result()
            h = self.helmet.get_batch_result()
            w = self.wrong_way.get_batch_result()

            self.count_car_display       = v["count_car"]
            self.count_motor_display     = v["count_motor"]
            self.speed_car_display       = v["speed_car"]
            self.speed_motor_display     = v["speed_motor"]
            self.count_violation_display = v["count_violation"]
            self.violation_ids_display   = v["violation_ids"]

            self.count_red_light_display = r["count_red_light"]
            self.red_light_ids_display   = r["red_light_ids"]

            self.count_no_helmet_display = h["count_no_helmet"]
            self.no_helmet_ids_display   = h["no_helmet_ids"]

            self.count_wrong_way_display = w["count_wrong_way"]

            self.plate_numbers_display   = list(set(self._plate_buffer))
            self._plate_buffer.clear()

            self.update_for_vehicle()

    # ── Vẽ thông tin lên frame ────────────────────────────────────────────────

    def draw_info_to_frame_output(self):
        try:
            ids     = self.vehicle.ids
            boxes   = self.vehicle.boxes
            classes = self.vehicle.classes
            speeds  = self.vehicle.speeds

            if ids is not None and len(ids) > 0:
                x1_arr = boxes[:, 0]; y1_arr = boxes[:, 1]
                x2_arr = boxes[:, 2]; y2_arr = boxes[:, 3]
                cx = ((x1_arr + x2_arr) // 2).astype(np.int32)
                cy = ((y1_arr + y2_arr) // 2).astype(np.int32)
                cx_adj = cx + self.roi_x_start
                cy_adj = cy + self.roi_y_start

                bx, by, bw, bh = self.region_bbox
                in_bbox = (
                    (cx_adj >= bx) & (cx_adj < bx + bw) &
                    (cy_adj >= by) & (cy_adj < by + bh)
                )
                valid_list = [
                    idx for idx in np.nonzero(in_bbox)[0]
                    if cv2.pointPolygonTest(
                        self.region_pts,
                        (int(cx_adj[idx]), int(cy_adj[idx])),
                        False
                    ) >= 0
                ]
                for idx in valid_list:
                    tid  = ids[idx]
                    spd  = speeds.get(tid, 0)
                    lim  = self.vehicle.speed_limit_motor if classes[idx] == 1 else self.vehicle.speed_limit_car
                    is_v = spd > 0 and spd > lim
                    color = (0, 165, 255) if is_v else ((0, 0, 255) if classes[idx] == 1 else (255, 0, 0))
                    label = f"! {spd} km/h" if is_v else f"{spd} km/h"
                    cv2.putText(self.frame_predict, label,
                                (cx[idx] - 50, cy[idx] - 15),
                                self.font, self.font_scale, color, self.font_thickness)
                    cv2.circle(self.frame_predict, (cx[idx], cy[idx]), 5, color, -1)

            self.frame_output[self.roi_y_start:, self.roi_x_start:] = self.frame_predict
            cv2.polylines(self.frame_output, [self.region_pts],
                          isClosed=True, color=(0, 255, 255), thickness=4)

            info_lines = [
                (f"Xe may: {self.count_motor_display} xe  {self.speed_motor_display} km/h", (0, 0, 200)),
                (f"Oto:    {self.count_car_display} xe  {self.speed_car_display} km/h",     (200, 0, 0)),
                (f"Vuot toc:  {self.count_violation_display}",  (0, 165, 255)),
                (f"Vuot den:  {self.count_red_light_display}",  (0, 0, 255)),
                (f"Khong mu:  {self.count_no_helmet_display}",  (0, 0, 180)),
                (f"Nguoc chieu: {self.count_wrong_way_display}",(0, 128, 255)),
            ]
            for i, (text, color) in enumerate(info_lines):
                cv2.putText(self.frame_output, text,
                            (8, 22 + i * 22),
                            self.font, 0.55, color, 2)

        except Exception as e:
            print(f"[{self.name}] Lỗi vẽ frame: {e}")

    # ── Main video loop ───────────────────────────────────────────────────────

    def process_on_single_video(self):
        video_path = os.path.abspath(self.path_video)
        if not os.path.exists(video_path):
            print(f"[{self.name}] File video không tồn tại: {video_path}")
            return

        cam = cv2.VideoCapture(video_path)
        if not cam.isOpened():
            print(f"[{self.name}] Không thể mở video: {video_path}")
            return

        print(f"[{self.name}] Đã mở video thành công.")
        target_size = (600, 400)

        try:
            while True:
                check, cap = cam.read()
                if not check:
                    cam.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                cap = cv2.resize(cap, target_size)
                time_now = datetime.now()
                delta = (time_now - self.time_pre_for_fps).total_seconds()
                fps = round(1 / delta) if delta > 0 else 0
                self.time_pre_for_fps = time_now
                cvzone.putTextRect(cap, f"FPS: {fps}", (516, 20),
                                   scale=1.1, thickness=2,
                                   colorT=(0, 255, 100), colorR=(50, 50, 50),
                                   border=2, colorB=(255, 255, 255))
                self.process_single_frame(cap)
                if self.show:
                    cv2.imshow(self.name, self.frame_output)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            print(f"[{self.name}] Dừng.")
        except Exception as e:
            print(f"[{self.name}] Lỗi: {e}")
        finally:
            cam.release()
            if self.show:
                cv2.destroyAllWindows()
