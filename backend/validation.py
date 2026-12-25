import cv2
import numpy as np

def decode_png(data):
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("请选择 PNG 文件。")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("需要可读取且带 Alpha 通道的 PNG。")
    if image.dtype != np.uint8 or not np.any(image[:, :, 3] > 127):
        raise ValueError("需要 8 位 RGBA PNG，且至少有一个可见像素。")
    return image


