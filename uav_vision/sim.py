"""Công cụ mô phỏng (chỉ dùng để kiểm thử, không chạy trên drone).

Dựng ảnh "mắt cá" giả: render cảnh bằng camera pinhole lý tưởng (K_new) rồi bóp méo theo mô hình
fisheye (K, D) bằng remap ngược. Nhờ đó kiểm tra được cả chuỗi khử méo -> detect -> PnP với đáp án đúng.
"""
import cv2
import numpy as np


def distort_maps(K, D, K_new, size):
    """Bản đồ: pixel ảnh méo (u,v) -> pixel ảnh pinhole lý tưởng (dùng cho remap)."""
    w, h = size
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    pts = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    n = cv2.fisheye.undistortPoints(pts, K, D).reshape(-1, 2)
    mx = (K_new[0, 0] * n[:, 0] + K_new[0, 2]).reshape(h, w).astype(np.float32)
    my = (K_new[1, 1] * n[:, 1] + K_new[1, 2]).reshape(h, w).astype(np.float32)
    return mx, my


def distort(rect_img, maps):
    return cv2.remap(rect_img, maps[0], maps[1], cv2.INTER_LINEAR, borderValue=255)


def render_marker(marker_img, K_new, size, rvec, tvec, L):
    """Ảnh pinhole chứa marker (nền trắng) + 4 góc đúng (TL,TR,BR,BL)."""
    h = marker_img.shape[0]
    src = np.array([[-.5, -.5], [h - .5, -.5], [h - .5, h - .5], [-.5, h - .5]], np.float32)
    obj = np.array([[-L / 2, L / 2, 0], [L / 2, L / 2, 0], [L / 2, -L / 2, 0], [-L / 2, -L / 2, 0]], np.float32)
    dst, _ = cv2.projectPoints(obj, rvec, tvec, K_new, None)
    dst = dst.reshape(4, 2).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(marker_img, H, size, flags=cv2.INTER_LINEAR, borderValue=255)
    return img, dst


def render_board(K_new, size, pattern, square, rvec, tvec, sq_px=40):
    """Ảnh pinhole chứa bàn cờ (pattern = số góc trong) nền trắng."""
    cols, rows = pattern
    nx, ny = cols + 3, rows + 3                      # (cols+1)x(rows+1) ô cờ + viền trắng 1 ô
    tex = np.full((ny * sq_px, nx * sq_px), 255, np.uint8)
    for j in range(rows + 1):
        for i in range(cols + 1):
            if (i + j) % 2 == 0:
                tex[(j + 1) * sq_px:(j + 2) * sq_px, (i + 1) * sq_px:(i + 2) * sq_px] = 0
    # góc trong (0,0) ở texture px (2*sq, 2*sq) <-> toạ độ 3D (0,0,0)
    def to3d(px, py):
        return [(px - 2 * sq_px) / sq_px * square, (py - 2 * sq_px) / sq_px * square, 0.0]
    corners_tex = np.array([[0, 0], [nx * sq_px, 0], [nx * sq_px, ny * sq_px], [0, ny * sq_px]], np.float32)
    obj = np.array([to3d(*c) for c in corners_tex], np.float32)
    dst, _ = cv2.projectPoints(obj, rvec, tvec, K_new, None)
    H = cv2.getPerspectiveTransform(corners_tex - 0.5, dst.reshape(4, 2).astype(np.float32))
    return cv2.warpPerspective(tex, H, size, flags=cv2.INTER_LINEAR, borderValue=255)


def degrade(img, rng, blur=1.0, noise=2.0):
    out = cv2.GaussianBlur(img, (0, 0), blur).astype(np.float32) + rng.normal(0, noise, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)
