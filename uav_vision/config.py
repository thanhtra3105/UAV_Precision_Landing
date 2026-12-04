"""Cấu hình trung tâm của hệ thống thị giác (chạy trên Raspberry Pi 5).

Đã đồng bộ với cấu hình thực tế trong aruco.py (IMX708, 1280x720, DICT_5X5_250, camera_calibration.npz).
"""
import os
import numpy as np

# ---------------- Marker ----------------
MARKER_ID = None                # None = nhận marker lớn nhất bất kỳ ID; đặt số cụ thể (vd 222) để lọc
MARKER_SIZE_M = 0.20            # cạnh NGOÀI của viền đen (m) -> khớp MARKER_LENGTH = 0.20 trong aruco.py
ARUCO_DICT = "DICT_5X5_250"     # khớp aruco.py
SUBPIX = True                   # bật tinh chỉnh góc sub-pixel

# ---------------- Camera ----------------
WIDTH, HEIGHT = 1280, 720       # PHẢI trùng với image_size trong camera_calibration.npz
FPS = 30
PICAM_FORMAT = "RGB888"         # khớp aruco.py (có thể đổi "YUV420" nếu muốn nhẹ hơn)
LENS_POSITION = 0.0             # Pi Camera 3 (IMX708): 0.0 = khóa lấy nét vô cực; None = không đặt
EXPOSURE_US = None              # ví dụ 4000 để giảm nhòe chuyển động (None = tự động)
ANALOGUE_GAIN = None

# ---------------- Hiệu chuẩn ----------------
# Tự tìm camera_calibration.npz ở thư mục hiện tại hoặc thư mục cha
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CALIB = os.path.join(_HERE, "camera_calibration.npz")
if not os.path.exists(_DEFAULT_CALIB):
    _DEFAULT_CALIB = os.path.join(os.path.dirname(_HERE), "camera_calibration.npz")
CALIB_FILE = _DEFAULT_CALIB

GUESS_MODEL = "fisheye"         # "fisheye" hoặc "pinhole" (chỉ dùng khi thiếu file hiệu chuẩn)
GUESS_FOV_DEG = 102.0           # FOV ngang danh định IMX708 Wide (~102 deg)
UNDISTORT_BALANCE = 0.5         # 0 = cắt vùng hợp lệ, 1 = giữ toàn bộ FOV
MODE = "corners"                # "corners": detect ảnh gốc, chỉ khử méo 4 góc (nhanh & an toàn với IMX708 1280x720) | "rectify": khử méo cả ảnh

# ---------------- Lọc kết quả ----------------
MAX_REPROJ_PX = 4.0             # sai số chiếu lại tối đa (px) để coi là hợp lệ
MIN_Z_M, MAX_Z_M = 0.10, 8.0
AMBIG_RATIO = 1.5               # err2/err1 nhỏ hơn ngưỡng -> gắn cờ nhập nhằng tư thế

# ---------------- Lắp đặt ----------------
# Camera chúc xuống, đặt ở trọng tâm, ĐỈNH ẢNH hướng về MŨI drone.
# Hệ camera (OpenCV): x phải, y xuống, z theo trục quang.
# Hệ thân FRD: x tiến, y phải, z xuống.  x_d = -y_c, y_d = +x_c, z_d = +z_c
CAM_TO_BODY = np.array([[0.0, -1.0, 0.0],
                        [1.0,  0.0, 0.0],
                        [0.0,  0.0, 1.0]])

# ---------------- UART ----------------
SERIAL_PORT = "/dev/serial0"
BAUD = 115200
