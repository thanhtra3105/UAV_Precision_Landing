"""Kiểm thử nhanh pipeline thị giác & giao thức UART (dùng camera_calibration.npz)."""
import sys
import cv2
import numpy as np

import config as C
import protocol as P
from vision import MarkerPipeline, load_calibration

fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))
    if not cond:
        fails.append(name)


print("== T1: giao thức UART 30 byte + CRC-16")
fr = P.encode(65538, 123456, 15, P.FLAG_VALID | P.FLAG_CALIBRATED, 0.123, -0.456, 1.250, 0.45, 7)
d = P.decode(fr)
check("độ dài 30 byte", len(fr) == 30)
check("giải mã đúng", d and d["seq"] == 2 and d["valid"] and abs(d["x"] - 0.123) < 1e-6 and d["marker_id"] == 7)
bad = bytearray(fr); bad[12] ^= 0xFF
check("CRC phát hiện lỗi", P.decode(bytes(bad)) is None)

print("== T2: nạp camera_calibration.npz & phát hiện ArUco (DICT_5X5_250, L=0.20m)")
calib = load_calibration(C.CALIB_FILE, (C.WIDTH, C.HEIGHT))
check("đã nạp file hiệu chuẩn thật", calib.calibrated, f"model={calib.model} size={calib.size} fx={calib.K[0,0]:.1f}")

pipe = MarkerPipeline(calib, mode="corners")
dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, C.ARUCO_DICT))
mk = cv2.aruco.generateImageMarker(dic, 7, 240)

# Dựng ảnh theo K thật ở khoảng cách z = 1.0 m, lệch (xc=+0.10, yc=-0.05) -> body (x=+0.05, y=+0.10, z=1.00)
L = C.MARKER_SIZE_M
obj = np.array([[-L/2, L/2, 0], [L/2, L/2, 0], [L/2, -L/2, 0], [-L/2, -L/2, 0]], np.float32)
rvec = np.array([[np.pi], [0.0], [0.0]], np.float64)
tvec = np.array([[0.10], [-0.05], [1.00]], np.float64)
dst, _ = cv2.fisheye.projectPoints(obj.reshape(1, 4, 3).astype(np.float64), rvec, tvec, calib.K, calib.D)
src = np.array([[-0.5, -0.5], [239.5, -0.5], [239.5, 239.5], [-0.5, 239.5]], np.float32)
H = cv2.getPerspectiveTransform(src, dst.reshape(4, 2).astype(np.float32))
test_img = cv2.warpPerspective(mk, H, calib.size, flags=cv2.INTER_LINEAR, borderValue=255)

pose, _, _ = pipe.process(test_img)
check("phát hiện marker & PnP hợp lệ", pose.valid, pose.reason)
if pose.valid:
    err_body = np.linalg.norm(pose.body - np.array([0.05, 0.10, 1.00])) * 100
    check("đổi hệ trục FRD & độ chính xác < 1 cm", err_body < 1.0,
          f"body={np.round(pose.body, 3).tolist()} err={err_body:.2f}cm")

print("\nTỔNG KẾT:", "TẤT CẢ ĐẠT" if not fails else f"CÓ LỖI: {fails}")
sys.exit(1 if fails else 0)
