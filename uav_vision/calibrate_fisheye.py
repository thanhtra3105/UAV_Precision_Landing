"""Hiệu chuẩn camera (mắt cá hoặc thường) bằng bàn cờ.

Bước 1 - chụp ảnh (chạy trên Pi, tự lưu khi thấy bàn cờ ở tư thế MỚI):
  python3 calibrate_fisheye.py capture --out calib_imgs --pattern 9x6 --target 30
Bước 2 - hiệu chuẩn:
  python3 calibrate_fisheye.py calibrate --imgs calib_imgs --pattern 9x6 --square 0.025 --out calib_fisheye.npz
Bước 3 - kiểm tra trực quan (ảnh trước/sau khử méo, đường thẳng phải thẳng):
  python3 calibrate_fisheye.py check --imgs calib_imgs --calib calib_fisheye.npz

--pattern = số GÓC TRONG (cột x hàng), ví dụ bàn cờ 10x7 ô có 9x6 góc trong.
--square  = cạnh một ô (mét) - đo bằng thước trên bản in/màn hình thật.
Chụp: 20-30 ảnh, có cả rìa và góc khung hình, nghiêng nhiều hướng, KHÓA lấy nét, cùng độ phân giải khi bay.
"""
import argparse
import glob
import os
import re
import sys

import cv2
import numpy as np

import config as C
from vision import Calibration, make_rectify, save_calibration



def _fe_flag(name):
    """Cờ fisheye: OpenCV 4.x ở cv2.fisheye.CALIB_*, OpenCV 5.x ở cv2.CALIB_*."""
    for mod, attr in ((cv2.fisheye, "CALIB_" + name), (cv2, "fisheye_CALIB_" + name), (cv2, "CALIB_" + name)):
        if hasattr(mod, attr):
            return getattr(mod, attr)
    raise AttributeError("Không tìm thấy cờ fisheye CALIB_" + name)

def parse_pattern(s):
    c, r = s.lower().split("x")
    return int(c), int(r)


def find_corners(gray, pattern):
    """Trả về góc (N,1,2) float32 hoặc None."""
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_ACCURACY)
        if ok:
            return c.reshape(-1, 1, 2).astype(np.float32)          # SB đã đạt độ chính xác sub-pixel
    ok, c = cv2.findChessboardCorners(gray, pattern,
                                      cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))


def board_points(pattern, square):
    objp = np.zeros((1, pattern[0] * pattern[1], 3), np.float64)
    objp[0, :, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return objp


def coverage(imgpoints, size, grid=4):
    """Tỉ lệ ô lưới (grid x grid) có góc bàn cờ rơi vào - đo độ phủ khung hình."""
    hit = np.zeros((grid, grid), bool)
    for p in imgpoints:
        for u, v in p.reshape(-1, 2):
            hit[min(int(v / size[1] * grid), grid - 1), min(int(u / size[0] * grid), grid - 1)] = True
    return hit.mean()


def calibrate_points(objpoints, imgpoints, size, model="fisheye"):
    """Trả về (Calibration, danh sách chỉ số ảnh được dùng, sai số từng ảnh)."""
    objpoints, imgpoints = list(objpoints), list(imgpoints)
    keep = list(range(len(objpoints)))
    while True:
        try:
            if model == "fisheye":
                K, D = np.zeros((3, 3)), np.zeros((4, 1))
                flags = _fe_flag('RECOMPUTE_EXTRINSIC') | _fe_flag('CHECK_COND') | _fe_flag('FIX_SKEW')
                rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
                    [o for o in objpoints], [i for i in imgpoints], size, K, D, None, None, flags,
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-8))
            else:
                rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
                    [o.reshape(-1, 3).astype(np.float32) for o in objpoints],
                    [i.reshape(-1, 1, 2) for i in imgpoints], size, None, None)
            break
        except cv2.error as e:           # CALIB_CHECK_COND: loại ảnh gây suy biến rồi thử lại
            m = re.search(r"input array (\d+)", str(e))
            if not m or len(objpoints) <= 6:
                raise
            bad = int(m.group(1))
            print(f"  loại ảnh #{keep[bad]} (ma trận suy biến)")
            del objpoints[bad], imgpoints[bad], keep[bad]
    errs = []
    for o, ip, rv, tv in zip(objpoints, imgpoints, rvecs, tvecs):
        if model == "fisheye":
            proj, _ = cv2.fisheye.projectPoints(o, rv, tv, K, D)
        else:
            proj, _ = cv2.projectPoints(o.reshape(-1, 3).astype(np.float32), rv, tv, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, axis=1)))))
    return Calibration(model, K, D.reshape(-1, 1), tuple(size), float(rms)), keep, errs


def cmd_capture(a):
    from camera import open_camera
    pattern, cam = parse_pattern(a.pattern), open_camera(a.source)
    os.makedirs(a.out, exist_ok=True)
    saved, last = len(glob.glob(os.path.join(a.out, "*.png"))), None
    print(f"Chụp tự động tới {a.target} ảnh. Di chuyển/nghiêng bàn cờ, phủ cả rìa khung. Ctrl+C để dừng.")
    try:
        while saved < a.target:
            gray, _ = cam.read()
            c = find_corners(gray, pattern)
            if c is None:
                continue
            feat = np.array([*c.reshape(-1, 2).mean(0), cv2.contourArea(cv2.convexHull(c.reshape(-1, 2)))])
            if last is not None and np.linalg.norm(feat[:2] - last[:2]) < 40 and abs(feat[2] / last[2] - 1) < 0.15:
                continue                                           # chưa đủ khác ảnh trước
            cv2.imwrite(os.path.join(a.out, f"img_{saved:03d}.png"), gray)
            last, saved = feat, saved + 1
            print(f"  [{saved}/{a.target}] đã lưu")
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


def cmd_calibrate(a):
    pattern = parse_pattern(a.pattern)
    objp = board_points(pattern, a.square)
    paths = sorted(glob.glob(os.path.join(a.imgs, "*.png")) + glob.glob(os.path.join(a.imgs, "*.jpg")))
    objpoints, imgpoints, names, size = [], [], [], None
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        size = size or (g.shape[1], g.shape[0])
        if (g.shape[1], g.shape[0]) != size:
            print(f"  bỏ {p}: khác kích thước"); continue
        c = find_corners(g, pattern)
        if c is None:
            print(f"  bỏ {p}: không thấy bàn cờ"); continue
        objpoints.append(objp.copy()); imgpoints.append(c.reshape(1, -1, 2).astype(np.float64)); names.append(p)
    print(f"Dùng {len(objpoints)}/{len(paths)} ảnh, kích thước {size}")
    if len(objpoints) < 10:
        sys.exit("Cần ít nhất ~10 ảnh tốt (khuyên 20-30).")
    print(f"Độ phủ khung hình: {100 * coverage(imgpoints, size):.0f}% (nên > 80%)")
    calib, keep, errs = calibrate_points(objpoints, imgpoints, size, a.model)
    save_calibration(a.out, calib)
    print(f"\nRMS (OpenCV) = {calib.rms:.3f} px | sai số chiếu lại trung bình = {np.mean(errs):.3f} px")
    print("K =\n", np.round(calib.K, 3), "\nD =", np.round(calib.D.ravel(), 6))
    worst = sorted(zip(errs, [names[i] for i in keep]), reverse=True)[:3]
    print("Ảnh sai số lớn nhất:", [(round(e, 2), os.path.basename(n)) for e, n in worst])
    print("Mục tiêu: RMS < 1.0 px (tốt nhất < 0.5). Nếu cao: chụp lại ảnh nhòe, bàn cờ không phẳng, đo lại --square.")
    print(f"Đã lưu {a.out}")


def cmd_check(a):
    d = np.load(a.calib)
    calib = Calibration(str(d["model"]), d["K"], d["D"], tuple(int(v) for v in d["size"]), float(d["rms"]))
    paths = sorted(glob.glob(os.path.join(a.imgs, "*.png")))[:3]
    for i, p in enumerate(paths):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if calib.model == "fisheye":
            _, m1, m2 = make_rectify(calib.K, calib.D, calib.size, C.UNDISTORT_BALANCE)
            u = cv2.remap(g, m1, m2, cv2.INTER_LINEAR)
        else:
            u = cv2.undistort(g, calib.K, calib.D)
        out = f"check_{i}.png"
        cv2.imwrite(out, np.hstack([g, u]))
        print("Đã lưu", out, "(trái: gốc, phải: sau khử méo)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", default="calib_imgs"); c.add_argument("--pattern", default="9x6")
    c.add_argument("--target", type=int, default=30); c.add_argument("--source", default="picam")
    k = sub.add_parser("calibrate")
    k.add_argument("--imgs", default="calib_imgs"); k.add_argument("--pattern", default="9x6")
    k.add_argument("--square", type=float, required=True); k.add_argument("--out", default=C.CALIB_FILE)
    k.add_argument("--model", default="fisheye", choices=["fisheye", "pinhole"])
    h = sub.add_parser("check")
    h.add_argument("--imgs", default="calib_imgs"); h.add_argument("--calib", default=C.CALIB_FILE)
    a = ap.parse_args()
    {"capture": cmd_capture, "calibrate": cmd_calibrate, "check": cmd_check}[a.cmd](a)
