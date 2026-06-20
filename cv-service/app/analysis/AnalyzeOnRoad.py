import os
from overrides import override
from app.analysis.AnalyzeOnRoadBase import AnalyzeOnRoadBase
from app.core.config import settings_metric_transport

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class AnalyzeOnRoad(AnalyzeOnRoadBase):
    """Kế thừa Base — ghi frame + info vào Manager().dict() để chia sẻ với process cha."""

    def __init__(self, path_video, meter_per_pixel, info_dict, frame_dict, region,
                 model_path=settings_metric_transport.MODELS_PATH,
                 time_step=30, is_draw=True,
                 device=settings_metric_transport.DEVICE,
                 iou=0.3, conf=0.2, show=False,
                 speed_limit_car: int = 50, speed_limit_motor: int = 40,
                 traffic_light_pixel=None, stop_line_y=None, helmet_model_path=None,
                 plate_model_path=None, valid_direction=None):
        super().__init__(path_video, meter_per_pixel, model_path, time_step,
                         is_draw, device, iou, conf, show, region,
                         speed_limit_car, speed_limit_motor,
                         traffic_light_pixel, stop_line_y, helmet_model_path,
                         plate_model_path, valid_direction)
        self.info_dict = info_dict
        self.frame_dict = frame_dict

    @override
    def update_for_frame(self):
        try:
            self.frame_dict["frame"] = self.frame_output
        except Exception as e:
            print(f"Loi cap nhat frame {self.name}: {e}")

    @override
    def update_for_vehicle(self):
        try:
            self.info_dict["count_car"]       = self.count_car_display
            self.info_dict["count_motor"]     = self.count_motor_display
            self.info_dict["speed_car"]       = self.speed_car_display
            self.info_dict["speed_motor"]     = self.speed_motor_display
            self.info_dict["count_violation"] = self.count_violation_display
            self.info_dict["count_red_light"] = self.count_red_light_display
            self.info_dict["count_no_helmet"]  = self.count_no_helmet_display
            self.info_dict["count_wrong_way"]  = self.count_wrong_way_display
            self.info_dict["violation_ids"]    = self.violation_ids_display
            self.info_dict["red_light_ids"]    = self.red_light_ids_display
            self.info_dict["no_helmet_ids"]    = self.no_helmet_ids_display
            self.info_dict["plate_numbers"]    = self.plate_numbers_display
        except Exception as e:
            print(f"Loi update info {self.name}: {e}")
