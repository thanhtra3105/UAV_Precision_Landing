"""Cấu hình trung tâm của hệ thống thị giác (chạy trên Raspberry Pi).

Chỉ sửa file này (hoặc dùng tham số dòng lệnh của main.py) khi đổi phần cứng.
"""
import numpy as np

# ---------------- Marker ----------------
MARKER_ID = 222                 # ID bãi đáp
MARKER_SIZE_M = 0.21            # cạnh NGOÀI của viền đen (m) -> đo bằng thước
ARUCO_DICT = "DICT_ARUCO_ORIGINAL"
SUBPIX = True                   # bật tinh chỉnh góc sub-pixel (mặc định của OpenCV là tắt)

# ---------------- Camera ----------------
WIDTH, HEIGHT = 640, 480        # PHẢI trùng với lúc hiệu chuẩn
FPS = 30
PICAM_FORMAT = "YUV420"         # lấy mặt phẳng Y làm ảnh xám; đổi "RGB888" nếu lỗi
LENS_POSITION = None            # Pi Camera 3: số dioptre để khóa lấy nét (0.0 = vô cực); None = không đặt
EXPOSURE_US = None              # ví dụ 4000 để giảm nhòe chuyển động (None = tự động)
ANALOGUE_GAIN = None

# ---------------- Hiệu chuẩn ----------------
CALIB_FILE = "calib_fisheye.npz"
# Khi chưa có file hiệu chuẩn: dùng ước lượng thô theo FOV (KẾT QUẢ CHƯA CÓ Ý NGHĨA ĐỊNH LƯỢNG,
# gói tin sẽ không có cờ CALIBRATED).
GUESS_MODEL = "fisheye"         # "fisheye" (equidistant) hoặc "pinhole"
GUESS_FOV_DEG = 120.0           # FOV ngang danh định của ống kính
UNDISTORT_BALANCE = 0.0         # 0 = cắt vùng hợp lệ, 1 = giữ toàn bộ FOV (khuyên thử 0.0-0.5)
MODE = "rectify"                # "rectify": khử méo cả ảnh rồi detect | "corners": detect ảnh gốc, khử méo 4 góc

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
