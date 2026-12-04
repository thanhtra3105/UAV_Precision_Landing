"""Chương trình chính trên Pi: camera -> ArUco -> (x,y,z) -> UART tới STM32.

Khác code cũ: vòng xử lý + gửi UART chạy ĐỘC LẬP với web (web chỉ là xem thử, tắt được),
mỗi khung đều gửi một gói (kể cả mất marker), có timestamp, tuổi phép đo và CRC, ghi log CSV.

Ví dụ:
  python3 main.py --calib calib_fisheye.npz --serial /dev/serial0
  python3 main.py --no-serial --preview 5000 --log run1.csv          # thử không cần STM32
  python3 main.py --source file:test.mp4 --no-serial --duration 20   # thử với video
"""
import argparse
import csv
import signal
import threading
import time

import cv2

import config as C
import protocol as P
from camera import open_camera
from vision import MarkerPipeline, annotate, load_calibration


class UartLink:
    """Gửi không chặn; tự mở lại cổng nếu tuột cáp."""

    def __init__(self, port, baud):
        self.port, self.baud, self.ser, self.next_try = port, baud, None, 0.0
        self.dropped = 0
        self._open()

    def _open(self):
        import serial
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.02)
            print(f"[+] Mở {self.port} @ {self.baud}")
        except Exception as e:
            self.ser = None
            self.next_try = time.monotonic() + 1.0
            print(f"[!] Không mở được {self.port}: {e}")

    def send(self, data: bytes):
        if self.ser is None:
            if time.monotonic() >= self.next_try:
                self._open()
            self.dropped += 1
            return
        try:
            self.ser.write(data)
        except Exception:
            self.dropped += 1
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser, self.next_try = None, time.monotonic() + 1.0

    def close(self):
        if self.ser:
            self.ser.close()


class Preview:
    """Web xem thử chạy luồng riêng; không bao giờ làm chậm vòng xử lý."""

    def __init__(self, port):
        from flask import Flask, Response
        self.lock, self.jpg = threading.Lock(), None
        app = Flask(__name__)

        @app.route("/")
        def index():
            return '<body style="background:#222"><img src="/video" style="width:640px"></body>'

        @app.route("/video")
        def video():
            def gen():
                while True:
                    with self.lock:
                        j = self.jpg
                    if j:
                        yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
                    time.sleep(0.1)                       # <= 10 fps
            return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

        threading.Thread(target=lambda: app.run(host="0.0.0.0", port=port, threaded=True),
                         daemon=True).start()
        print(f"[+] Xem thử: http://<IP_Pi>:{port}")

    def update(self, vis):
        ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.lock:
                self.jpg = buf.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="picam")
    ap.add_argument("--calib", default=C.CALIB_FILE)
    ap.add_argument("--mode", default=C.MODE, choices=["rectify", "corners"])
    ap.add_argument("--serial", default=C.SERIAL_PORT)
    ap.add_argument("--baud", type=int, default=C.BAUD)
    ap.add_argument("--no-serial", action="store_true")
    ap.add_argument("--preview", type=int, default=0, help="cổng web xem thử (0 = tắt)")
    ap.add_argument("--log", default="")
    ap.add_argument("--duration", type=float, default=0, help="giây (0 = chạy đến Ctrl+C)")
    a = ap.parse_args()

    cam = open_camera(a.source)
    calib = load_calibration(a.calib, (C.WIDTH, C.HEIGHT))
    pipe = MarkerPipeline(calib, mode=a.mode)
    link = None if a.no_serial else UartLink(a.serial, a.baud)
    prev = Preview(a.preview) if a.preview else None
    logf = open(a.log, "w", newline="") if a.log else None
    log = csv.writer(logf) if logf else None
    if log:
        log.writerow(["t_s", "seq", "valid", "reason", "x", "y", "z", "xc", "yc", "zc", "reproj_px",
                      "ambig_ratio", "age_ms", "remap_ms", "detect_ms", "pnp_ms", "loop_ms"])
    flags_base = P.FLAG_CALIBRATED if calib.calibrated else 0

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    print(f"[+] Chạy: mode={pipe.mode} marker={C.MARKER_ID} L={C.MARKER_SIZE_M} m "
          f"hiệu chuẩn={'CÓ' if calib.calibrated else 'KHÔNG (ước lượng thô)'}")

    t_start = time.perf_counter()
    seq, n, nvalid, t_stat, last_loop = 0, 0, 0, time.perf_counter(), time.perf_counter()
    acc = dict(remap=0.0, detect=0.0, pnp=0.0)
    try:
        while not stop.is_set():
            gray, t_cap = cam.read()
            pose, img, tim = pipe.process(gray)
            t_send = time.perf_counter()
            flags = flags_base | (P.FLAG_VALID if pose.valid else 0) | (P.FLAG_AMBIGUOUS if pose.ambiguous else 0)
            x, y, z = pose.body if pose.valid else (0.0, 0.0, 0.0)
            pkt = P.encode(seq, (t_cap - t_start) * 1e3, (t_send - t_cap) * 1e3, flags, x, y, z,
                           pose.reproj_px if pose.valid else 0.0, pose.marker_id if pose.valid else 0)
            if link:
                link.send(pkt)
            now = time.perf_counter()
            if log:
                log.writerow([f"{t_cap - t_start:.4f}", seq, int(pose.valid), pose.reason, f"{x:.4f}", f"{y:.4f}",
                              f"{z:.4f}", *[f"{v:.4f}" for v in pose.tvec_cam], f"{pose.reproj_px:.3f}",
                              f"{pose.ambig_ratio:.2f}", f"{(t_send - t_cap) * 1e3:.2f}",
                              f"{tim['remap']:.2f}", f"{tim['detect']:.2f}", f"{tim['pnp']:.2f}",
                              f"{(now - last_loop) * 1e3:.2f}"])
            last_loop = now
            if prev and seq % 3 == 0:
                prev.update(annotate(img, pose))
            seq += 1
            n += 1
            nvalid += pose.valid
            for k in acc:
                acc[k] += tim[k]
            if now - t_stat >= 1.0:
                print(f"fps={n / (now - t_stat):5.1f} valid={100 * nvalid / n:3.0f}% "
                      f"remap={acc['remap'] / n:4.1f} detect={acc['detect'] / n:4.1f} pnp={acc['pnp'] / n:4.2f} ms "
                      + (f"xyz=({x:+.3f},{y:+.3f},{z:.3f})" if pose.valid else f"[{pose.reason}]"))
                n = nvalid = 0
                acc = dict(remap=0.0, detect=0.0, pnp=0.0)
                t_stat = now
            if a.duration and now - t_start >= a.duration:
                break
    finally:
        cam.close()
        if link:
            link.close()
        if logf:
            logf.close()
        print("[!] Đã dừng.")


if __name__ == "__main__":
    main()
