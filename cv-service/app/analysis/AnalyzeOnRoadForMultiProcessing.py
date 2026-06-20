import os
import time
from multiprocessing import Process, Manager, freeze_support
from app.analysis.AnalyzeOnRoad import AnalyzeOnRoad
from app.core.config import settings_metric_transport
from app.utils.frame_utils import convert_frame_to_byte

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class AnalyzeOnRoadForMultiprocessing:
    """Quản lý N process con — mỗi process xử lý 1 video/camera."""

    def __init__(
        self,
        regions=settings_metric_transport.REGIONS,
        path_videos=settings_metric_transport.PATH_VIDEOS,
        meter_per_pixels=settings_metric_transport.METER_PER_PIXELS,
        show=False,
        is_join_processes=False,
    ):
        self.path_videos = path_videos
        self.meter_per_pixels = meter_per_pixels
        self.regions = regions
        self.manager = Manager()
        self.shared_data = self.manager.dict()
        self.show = show
        self.processes = []
        self.names = []
        self.is_join_processes = is_join_processes
        self._cleaned_up = False

    def cleanup_processes(self):
        if self._cleaned_up:
            return
        self._cleaned_up = True
        for p in self.processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
        try:
            self.manager.shutdown()
        except Exception:
            pass
        print("[cv-service] Tat ca processes da dung.")

    @staticmethod
    def _run_process(region, path_video, meter_per_pixel, info_dict, frame_dict, show,
                     speed_limit_car=50, speed_limit_motor=40,
                     traffic_light_pixel=None, stop_line_y=None, helmet_model_path=None,
                     plate_model_path=None, valid_direction=None):
        import sys
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
        os.environ["PYTHONIOENCODING"] = "utf-8"
        try:
            analyzer = AnalyzeOnRoad(
                path_video=path_video,
                meter_per_pixel=meter_per_pixel,
                info_dict=info_dict,
                frame_dict=frame_dict,
                show=show,
                region=region,
                speed_limit_car=speed_limit_car,
                speed_limit_motor=speed_limit_motor,
                traffic_light_pixel=traffic_light_pixel,
                stop_line_y=stop_line_y,
                helmet_model_path=helmet_model_path,
                plate_model_path=plate_model_path,
                valid_direction=valid_direction,
            )
            analyzer.process_on_single_video()
        except Exception as e:
            print(f"Loi process {path_video}: {e}")

    def run_multiprocessing(self):
        freeze_support()
        from app.core.config import get_speed_limit, get_traffic_light_config, get_valid_direction, HELMET_MODEL_PATH, PLATE_MODEL_PATH

        for path_video, meter_per_pixel, region in zip(
            self.path_videos, self.meter_per_pixels, self.regions
        ):
            name = os.path.splitext(os.path.basename(path_video))[0]
            self.names.append(name)

            if not os.path.exists(path_video):
                print(f"[cv-service] CANH BAO: Video khong ton tai: {path_video}")
                continue

            info_dict = self.manager.dict({
                "count_car":       0,
                "count_motor":     0,
                "speed_car":       0,
                "speed_motor":     0,
                "count_violation": 0,
                "count_red_light": 0,
                "count_no_helmet": 0,
                "count_wrong_way": 0,
                "violation_ids":   [],
                "red_light_ids":   [],
                "no_helmet_ids":   [],
                "plate_numbers":   [],
            })
            frame_dict = self.manager.dict({"frame": ""})

            self.shared_data[name] = {"info": info_dict, "frame": frame_dict}

            speed_limit   = get_speed_limit(name)
            light_cfg     = get_traffic_light_config(name)
            valid_dir     = get_valid_direction(name)

            p = Process(
                target=self._run_process,
                args=(
                    region, path_video, meter_per_pixel,
                    info_dict, frame_dict, self.show,
                    speed_limit["car"], speed_limit["motor"],
                    light_cfg["light_pixel"], light_cfg["stop_line_y"],
                    HELMET_MODEL_PATH,
                    PLATE_MODEL_PATH, valid_dir,
                ),
            )
            self.processes.append(p)

        for p in self.processes:
            p.start()

        if self.is_join_processes:
            for p in self.processes:
                if p.is_alive():
                    p.join(timeout=10)

    def get_frame_road(self, road_name: str) -> bytes:
        if road_name not in self.names:
            return b""
        raw = self.shared_data[road_name]["frame"].get("frame", b"")
        return convert_frame_to_byte(raw)

    def get_info_road(self, road_name: str) -> dict:
        if road_name not in self.names:
            return {}
        return dict(self.shared_data[road_name]["info"])
