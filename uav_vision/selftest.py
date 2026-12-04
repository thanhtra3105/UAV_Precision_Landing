"""Kiểm thử trên dữ liệu MÔ PHỎNG (không cần camera/Pi):  python3 selftest.py

Lưu ý: đây là ảnh tổng hợp với mô hình mắt cá giả định, KHÔNG thay thế thử nghiệm trên camera thật.
"""
import os
import sys
import tempfile

import cv2
import numpy as np

import config as C
import protocol as P
import sim
from calibrate_fisheye import board_points, calibrate_points, find_corners
from vision import Calibration, MarkerPipeline, make_rectify

rng = np.random.default_rng(7)
SIZE = (640, 480)
K_TRUE = np.array([[230.0, 0, 320.0], [0, 230.0, 240.0], [0, 0, 1]])
D_TRUE = np.array([[0.01], [-0.005], [0.0], [0.0]])
BALANCE = 0.5
fails = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))
    if not cond:
        fails.append(name)


# ---------------------------------------------------------------- T1 giao thức
print("== T1: giao thức")
fr = P.encode(65535 + 3, 123456, 42, P.FLAG_VALID | P.FLAG_CALIBRATED, 0.123, -0.456, 1.789, 0.87, 222)
d = P.decode(fr)
check("độ dài 30 byte", len(fr) == 30)
check("giải mã đúng", d and d["seq"] == 2 and d["valid"] and abs(d["x"] - 0.123) < 1e-6 and d["marker_id"] == 222
      and abs(d["reproj_px"] - 0.87) < 1e-9 and d["age_ms"] == 42)
bad = bytearray(fr); bad[15] ^= 0x01
check("CRC phát hiện lỗi 1 bit", P.decode(bytes(bad)) is None)
check("CRC-16/CCITT-FALSE chuẩn ('123456789' -> 0x29B1)", P.crc16_ccitt(b"123456789") == 0x29B1)

# ---------------------------------------------------------------- T2 pipeline mắt cá đầu-cuối
print("== T2: pipeline mắt cá (khử méo -> detect -> PnP) trên ảnh mô phỏng")
K_new, _, _ = make_rectify(K_TRUE, D_TRUE, SIZE, BALANCE)
print(f"   K_new fx={K_new[0, 0]:.1f}")
maps = sim.distort_maps(K_TRUE, D_TRUE, K_new, SIZE)
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
mk222 = cv2.aruco.generateImageMarker(dic, 222, 200)
mk5 = cv2.aruco.generateImageMarker(dic, 5, 200)
L = C.MARKER_SIZE_M
Rx = cv2.Rodrigues(np.array([np.pi, 0, 0.0]))[0]


def random_pose(z):
    tilt = np.deg2rad(rng.uniform(-12, 12, 2))
    yaw = rng.uniform(-np.pi, np.pi)
    R = cv2.Rodrigues(np.array([tilt[0], tilt[1], 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, yaw]))[0] @ Rx
    t = np.array([rng.uniform(-.18, .18) * z, rng.uniform(-.14, .14) * z, z])
    return cv2.Rodrigues(R)[0], t.reshape(3, 1)


calib_true = Calibration("fisheye", K_TRUE, D_TRUE, SIZE, 0.0)
stats = {}
for mode in ("rectify", "corners"):
    pipe = MarkerPipeline(calib_true, mode=mode, balance=BALANCE)
    for z in (0.4, 0.6, 0.8, 1.0, 1.5):
        errs, miss = [], 0
        for _ in range(40):
            rvec, tvec = random_pose(z)
            rect, _ = sim.render_marker(mk222, K_new, SIZE, rvec, tvec, L)
            img = sim.degrade(sim.distort(rect, maps), rng)
            pose, _, _ = pipe.process(img)
            if not pose.valid:
                miss += 1
                continue
            errs.append(pose.tvec_cam - tvec.flatten())
        e = np.abs(np.array(errs)) * 100 if errs else np.full((1, 3), np.nan)
        stats[(mode, z)] = (miss, e.mean(0))
        print(f"   {mode:8s} z={z:.1f} m: mất/không hợp lệ {miss}/40, |lỗi| TB (cm) x,y,z = {np.round(e.mean(0), 2).tolist()}")
for (mode, z), (miss, e) in stats.items():
    if z <= 1.0:   # 1.5 m: giới hạn độ phân giải (~2 px/ô), chỉ báo cáo
        check(f"{mode} z={z}: ít mất marker & lỗi < 2 cm", miss <= 4 and np.all(e < 2.0))

# ---------------------------------------------------------------- T3 chưa hiệu chuẩn (ước lượng thô)
print("== T3: chưa hiệu chuẩn (K ước lượng theo FOV, D=0) - chỉ để thấy mức sai")
guess = Calibration("fisheye", np.array([[183.0, 0, 320], [0, 183.0, 240], [0, 0, 1]]), np.zeros((4, 1)), SIZE, is_guess=True)
pipe_g = MarkerPipeline(guess, mode="rectify", balance=BALANCE)
errs = []
for _ in range(40):
    rvec, tvec = random_pose(0.5)
    rect, _ = sim.render_marker(mk222, K_new, SIZE, rvec, tvec, L)
    pose, _, _ = pipe_g.process(sim.degrade(sim.distort(rect, maps), rng))
    if pose.valid:
        errs.append(pose.tvec_cam - tvec.flatten())
e = np.abs(np.array(errs)) * 100 if errs else np.full((1, 3), np.nan)
print(f"   z=0.5 m, K sai: |lỗi| TB (cm) x,y,z = {np.round(e.mean(0), 1).tolist()}  (so với ~0.x cm khi đã hiệu chuẩn)")
check("cờ calibrated=False cho ước lượng thô", not guess.calibrated)

# ---------------------------------------------------------------- T4 hiệu chuẩn từ ảnh bàn cờ mô phỏng
print("== T4: hiệu chuẩn mắt cá từ ảnh bàn cờ mô phỏng")
pattern, square = (9, 6), 0.03
objp = board_points(pattern, square)
objs, imgs, found = [], [], 0
for i in range(30):
    z = rng.uniform(0.28, 0.45)
    tilt = np.deg2rad(rng.uniform(-30, 30, 2))
    R = cv2.Rodrigues(np.array([tilt[0], tilt[1], rng.uniform(-.4, .4)]))[0]
    t = np.array([rng.uniform(-.06, .06) - 4 * square, rng.uniform(-.05, .05) - 2.5 * square, z])  # tâm bàn cờ gần trục
    rect = sim.render_board(K_new, SIZE, pattern, square, cv2.Rodrigues(R)[0], t.reshape(3, 1))
    img = sim.degrade(sim.distort(rect, maps), rng, blur=0.8, noise=1.5)
    c = find_corners(img, pattern)
    if c is not None:
        found += 1
        objs.append(objp.copy()); imgs.append(c.reshape(1, -1, 2).astype(np.float64))
print(f"   tìm thấy bàn cờ ở {found}/30 ảnh")
check("tìm được >= 15 ảnh bàn cờ", found >= 15)
if found >= 10:
    cal, keep, errs = calibrate_points(objs, imgs, SIZE, "fisheye")
    fx_err = abs(cal.K[0, 0] - K_TRUE[0, 0]) / K_TRUE[0, 0] * 100
    print(f"   RMS={cal.rms:.3f}px | fx={cal.K[0, 0]:.1f} (đúng 230) | fy={cal.K[1, 1]:.1f} | cx={cal.K[0, 2]:.1f} cy={cal.K[1, 2]:.1f}"
          f" | D={np.round(cal.D.ravel(), 4).tolist()} (đúng {D_TRUE.ravel().tolist()})")
    check("RMS < 1 px và fx sai < 3%", cal.rms < 1.0 and fx_err < 3.0, f"fx_err={fx_err:.2f}%")

# ---------------------------------------------------------------- T5 trường hợp lỗi
print("== T5: trường hợp lỗi")
pose, _, _ = pipe_g.process(np.full((480, 640), 255, np.uint8))
check("ảnh trắng -> không hợp lệ (no_marker)", (not pose.valid) and pose.reason == "no_marker")
rvec, tvec = random_pose(1.0)
rect, _ = sim.render_marker(mk5, K_new, SIZE, rvec, tvec, L)
pose, _, _ = MarkerPipeline(calib_true, balance=BALANCE).process(sim.distort(rect, maps))
check("marker ID khác -> wrong_id", (not pose.valid) and pose.reason == "wrong_id", pose.reason)

print("\nTỔNG KẾT:", "TẤT CẢ ĐẠT" if not fails else f"CÓ LỖI: {fails}")
sys.exit(1 if fails else 0)
