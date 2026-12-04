"""Nguồn ảnh: Pi Camera (Picamera2), webcam/OpenCV, hoặc file video. Luôn trả về ảnh xám uint8."""
import time

import cv2
import numpy as np

import config as C


class PiCamera:
    def __init__(self, w=C.WIDTH, h=C.HEIGHT, fps=C.FPS):
        from picamera2 import Picamera2          # chỉ import khi chạy trên Pi
        self.w, self.h = w, h
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": (w, h), "format": C.PICAM_FORMAT},
            controls={"FrameDurationLimits": (int(1e6 / fps), int(1e6 / fps))})
        self.cam.configure(cfg)
        self.cam.start()
        ctrl = {}
        if C.LENS_POSITION is not None:
            ctrl.update({"AfMode": 0, "LensPosition": float(C.LENS_POSITION)})   # 0 = manual
        if C.EXPOSURE_US is not None:
            ctrl.update({"AeEnable": False, "ExposureTime": int(C.EXPOSURE_US)})
            if C.ANALOGUE_GAIN is not None:
                ctrl["AnalogueGain"] = float(C.ANALOGUE_GAIN)
        if ctrl:
            try:
                self.cam.set_controls(ctrl)
            except Exception as e:                # camera không hỗ trợ (vd. không có AF)
                print(f"[!] Không đặt được controls {ctrl}: {e}")
        time.sleep(0.3)

    def read(self):
        arr = self.cam.capture_array("main")
        t = time.perf_counter()
        if arr.ndim == 2:                          # YUV420: mặt phẳng Y nằm ở h hàng đầu
            gray = np.ascontiguousarray(arr[:self.h, :self.w])
        elif arr.shape[2] == 3:                    # RGB888 của Picamera2 có thứ tự byte BGR
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
        return gray, t

    def close(self):
        self.cam.stop()


class CvCamera:
    """source = 'cv:0' (webcam) hoặc 'file:/duong/dan.mp4'."""

    def __init__(self, source, w=C.WIDTH, h=C.HEIGHT):
        kind, _, arg = source.partition(":")
        self.is_file = kind == "file"
        self.still = None
        if self.is_file and arg.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            self.still = cv2.imread(arg)                # ảnh tĩnh: phát lại mãi
            if self.still is None:
                raise RuntimeError(f"Không đọc được ảnh {arg}")
            self.cap = None
            self.w, self.h = w, h
            return
        self.cap = cv2.VideoCapture(arg if self.is_file else int(arg))
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if not self.cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn {source}")
        self.w, self.h = w, h

    def read(self):
        if self.still is not None:
            ok, frame = True, self.still.copy()
        else:
            ok, frame = self.cap.read()
        if not ok and self.is_file:                # lặp lại video
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Không đọc được khung hình")
        t = time.perf_counter()
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h))
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), t

    def close(self):
        if self.cap is not None:
            self.cap.release()


def open_camera(source="picam"):
    return PiCamera() if source == "picam" else CvCamera(source)
