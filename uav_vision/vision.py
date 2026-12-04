"""Lõi thị giác: ảnh xám -> (x, y, z) của tâm marker trong hệ thân FRD.

Chuỗi xử lý:
  [khử méo mắt cá] -> detectMarkers -> [sub-pixel] -> solvePnP(IPPE_SQUARE) -> kiểm tra -> đổi hệ trục
"""
import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import config as C


@dataclass
class Calibration:
    model: str                 # "fisheye" | "pinhole"
    K: np.ndarray
    D: np.ndarray
    size: tuple                # (w, h)
    rms: float = float("nan")
    is_guess: bool = False

    @property
    def calibrated(self) -> bool:
        return not self.is_guess


def save_calibration(path, calib: Calibration):
    np.savez(path, model=calib.model, K=calib.K, D=calib.D, size=np.array(calib.size), rms=calib.rms)


def load_calibration(path, size, guess_model=C.GUESS_MODEL, guess_fov_deg=C.GUESS_FOV_DEG) -> Calibration:
    w, h = size
    if path and os.path.exists(path):
        d = np.load(path, allow_pickle=False)
        if "camera_matrix" in d and "dist_coeffs" in d:
            K = d["camera_matrix"].astype(np.float64)
            D = d["dist_coeffs"].astype(np.float64).reshape(-1, 1)
            csize = tuple(int(v) for v in d["image_size"]) if "image_size" in d else (
                tuple(int(v) for v in d["size"]) if "size" in d else (w, h))
            model = str(d["model"]) if "model" in d else ("fisheye" if D.size == 4 else "pinhole")
            rms = float(d["rms"]) if "rms" in d else 0.5
        else:
            csize = tuple(int(v) for v in d["size"])
            K = d["K"].astype(np.float64)
            D = d["D"].astype(np.float64).reshape(-1, 1)
            model = str(d["model"])
            rms = float(d["rms"])
        if csize != (w, h):
            raise ValueError(f"Hiệu chuẩn cho {csize} nhưng camera chạy {(w, h)}: phải hiệu chuẩn lại.")
        return Calibration(model, K, D, csize, rms)

    half = math.radians(guess_fov_deg) / 2
    f = (w / 2) / (half if guess_model == "fisheye" else math.tan(half))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    D = np.zeros((4 if guess_model == "fisheye" else 5, 1))
    print(f"[!] Không có file hiệu chuẩn '{path}': dùng ước lượng thô (FOV {guess_fov_deg} deg). "
          f"Tọa độ x,y,z CHƯA đáng tin.")
    return Calibration(guess_model, K, D, (w, h), is_guess=True)


@dataclass
class Pose:
    valid: bool = False
    reason: str = "no_marker"
    tvec_cam: np.ndarray = field(default_factory=lambda: np.zeros(3))
    body: np.ndarray = field(default_factory=lambda: np.zeros(3))   # (x_d, y_d, z_d) FRD
    rvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    reproj_px: float = float("nan")
    ambig_ratio: float = float("inf")
    ambiguous: bool = False
    marker_id: int = -1
    corners: np.ndarray = None


def make_rectify(K, D, size, balance):
    """K_new và bản đồ remap cho ống kính fisheye."""
    K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, size, np.eye(3), balance=balance)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_new, size, cv2.CV_16SC2)
    return K_new, m1, m2


class MarkerPipeline:
    def __init__(self, calib: Calibration, mode=C.MODE, marker_id=C.MARKER_ID, marker_size=C.MARKER_SIZE_M,
                 subpix=C.SUBPIX, balance=C.UNDISTORT_BALANCE, aruco_dict=C.ARUCO_DICT):
        self.calib, self.marker_id = calib, marker_id
        self.mode = mode if calib.model == "fisheye" else "pinhole"
        L = marker_size
        # Thứ tự góc OpenCV trả về: TL, TR, BR, BL (yêu cầu của IPPE_SQUARE)
        self.obj = np.array([[-L / 2, L / 2, 0], [L / 2, L / 2, 0],
                             [L / 2, -L / 2, 0], [-L / 2, -L / 2, 0]], np.float32)
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, aruco_dict))
        p = cv2.aruco.DetectorParameters()
        p.adaptiveThreshWinSizeMin = 3
        p.adaptiveThreshWinSizeMax = 23
        p.adaptiveThreshWinSizeStep = 10
        p.minMarkerPerimeterRate = 0.02
        p.maxMarkerPerimeterRate = 4.0
        if subpix:
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(d, p)
        self.map1 = self.map2 = None
        if self.mode == "rectify":
            self.K_pnp, self.map1, self.map2 = make_rectify(calib.K, calib.D, calib.size, balance)
            self.D_pnp, self.px_scale = np.zeros((4, 1)), 1.0
        elif self.mode == "corners":
            self.K_pnp, self.D_pnp = np.eye(3), np.zeros((4, 1))
            self.px_scale = float(calib.K[0, 0])
        else:
            self.K_pnp, self.D_pnp, self.px_scale = calib.K, calib.D.reshape(-1, 1), 1.0

    def process(self, gray):
        """Trả về (Pose, ảnh_đã_xử_lý, dict thời gian ms)."""
        t0 = time.perf_counter()
        img = cv2.remap(gray, self.map1, self.map2, cv2.INTER_LINEAR) if self.mode == "rectify" else gray
        t1 = time.perf_counter()
        corners, ids, _ = self.detector.detectMarkers(img)
        t2 = time.perf_counter()
        pose = self._estimate(corners, ids)
        t3 = time.perf_counter()
        return pose, img, dict(remap=(t1 - t0) * 1e3, detect=(t2 - t1) * 1e3, pnp=(t3 - t2) * 1e3)

    def _estimate(self, corners, ids) -> Pose:
        if ids is None:
            return Pose(reason="no_marker")
        if self.marker_id is None:
            idx = list(range(len(ids.flatten())))
        else:
            idx = [i for i, v in enumerate(ids.flatten()) if int(v) == self.marker_id]
        if not idx:
            return Pose(reason="wrong_id")
        i = max(idx, key=lambda k: cv2.contourArea(corners[k][0].astype(np.float32)))
        pts = corners[i][0].astype(np.float32)
        pose = Pose(marker_id=int(ids.flatten()[i]), corners=pts)

        pts_pnp = pts
        if self.mode == "corners":
            pts_pnp = cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64),
                                                  self.calib.K, self.calib.D).reshape(-1, 2).astype(np.float32)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(self.obj, pts_pnp, self.K_pnp, self.D_pnp,
                                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if n < 1:
            pose.reason = "pnp_fail"
            return pose
        order = np.argsort(errs.flatten())
        b = order[0]
        e1 = float(errs.flatten()[b]) * self.px_scale
        if n >= 2:
            e2 = float(errs.flatten()[order[1]]) * self.px_scale
            pose.ambig_ratio = e2 / e1 if e1 > 1e-9 else float("inf")
        pose.ambiguous = pose.ambig_ratio < C.AMBIG_RATIO
        pose.rvec, pose.tvec_cam = rvecs[b].flatten(), tvecs[b].flatten()
        pose.reproj_px = e1
        pose.body = C.CAM_TO_BODY @ pose.tvec_cam

        R, _ = cv2.Rodrigues(pose.rvec)
        z = pose.tvec_cam[2]
        if not (C.MIN_Z_M < z < C.MAX_Z_M):
            pose.reason = "z_out_of_range"
        elif R[2, 2] >= 0:
            pose.reason = "facing_away"
        elif e1 > C.MAX_REPROJ_PX:
            pose.reason = "high_reproj"
        else:
            pose.valid, pose.reason = True, "ok"
        return pose


def annotate(img, pose: Pose, extra=""):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    if pose.corners is not None:
        c = pose.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [c], True, (0, 255, 0) if pose.valid else (0, 0, 255), 2)
        cv2.circle(vis, tuple(c[0, 0]), 5, (255, 0, 0), -1)
    if pose.valid:
        x, y, z = pose.body
        cv2.putText(vis, f"ID:{pose.marker_id} x={x:+.3f} y={y:+.3f} z={z:.3f} m rp={pose.reproj_px:.2f}px", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    else:
        cv2.putText(vis, f"INVALID: {pose.reason}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    if extra:
        cv2.putText(vis, extra, (8, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return vis
