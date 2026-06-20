import re
import numpy as np


class PlateOCR:
    """Module 5 — Đọc text biển số xe bằng PaddleOCR.
    Pretrained cho biển số Việt Nam — không cần train lại.

    TRẠNG THÁI: Cần cài thư viện.
    Cài đặt: pip install paddlepaddle paddleocr"""

    # Regex biển số VN: 2 số + 1-2 chữ + dấu - + 4-5 số
    # VD: 51A-12345, 29B1-678.90, 30G-123.45
    _PLATE_PATTERN = re.compile(r'\d{2}[A-Z]\d?[-.]?\d{4,5}')

    def __init__(self):
        self.ocr = None
        try:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
            print("[PlateOCR] PaddleOCR sẵn sàng.")
        except ImportError:
            print("[PlateOCR] Chưa cài PaddleOCR — pip install paddlepaddle paddleocr")
        except Exception as e:
            print(f"[PlateOCR] Lỗi khởi tạo: {e}")

    def is_available(self) -> bool:
        return self.ocr is not None

    def read(self, plate_crop: np.ndarray) -> str:
        """Đọc text biển số từ crop ảnh.

        Returns:
            Biển số dạng '51A-12345' hoặc '' nếu không đọc được.
        """
        if self.ocr is None or plate_crop is None or plate_crop.size == 0:
            return ""
        try:
            result = self.ocr.ocr(plate_crop, cls=True)
            if not result or not result[0]:
                return ""
            # Lấy text có confidence cao nhất
            best = max(result[0], key=lambda x: x[1][1])
            raw_text = best[1][0].replace(" ", "").upper()
            match = self._PLATE_PATTERN.search(raw_text)
            return match.group() if match else raw_text
        except Exception as e:
            print(f"[PlateOCR] Lỗi đọc biển: {e}")
            return ""
