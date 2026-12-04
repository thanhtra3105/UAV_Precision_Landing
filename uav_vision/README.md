# Hạ cánh chính xác bằng ArUco — phần code Raspberry Pi 5 + parser STM32

## Cấu trúc
- `config.py`   : toàn bộ hằng số (ID marker 222, cạnh 0.21 m, độ phân giải, cổng UART, chế độ...).
- `vision.py`   : khử méo mắt cá → `detectMarkers` → `solvePnP(IPPE_SQUARE)` → (x,y,z), kiểm tra hợp lệ.
- `camera.py`   : picamera2 (Pi), webcam `cv:0`, video/ảnh `file:đường_dẫn`.
- `protocol.py` : khung UART 30 byte, CRC-16/CCITT-FALSE.
- `main.py`     : vòng lặp chụp → tính → gửi UART, log CSV, xem trước (Flask).
- `calibrate_fisheye.py` : chụp bàn cờ, hiệu chuẩn fisheye, kiểm tra.
- `sim.py`, `selftest.py` : mô phỏng và kiểm thử tự động.
- `fc/vision_rx.[ch]`, `fc/test_vision_rx.c` : bộ nhận gói trên STM32 (không phụ thuộc HAL).

## Chạy
    pip install opencv-contrib-python numpy flask pyserial   # Pi: sudo apt install python3-picamera2
    python3 selftest.py                                      # kiểm thử mô phỏng
    python3 main.py --no-serial --preview --log run.csv      # chưa nối FC
    python3 main.py --serial /dev/serial0 --baud 115200      # gửi sang FC
Dùng `python3` thường (không dùng `-I`).

## Hiệu chuẩn (bắt buộc trước khi bay)
1. In bàn cờ 9x6 ô trong (10x7 ô vuông) lên giấy cứng phẳng, đo cạnh ô thật bằng thước (m).
2. Khóa lấy nét (đặt `LENS_POSITION` trong config nếu dùng camera AF) và dùng ĐÚNG độ phân giải khi bay.
3. `python3 calibrate_fisheye.py capture --out calib_imgs` : 25–30 ảnh, nghiêng nhiều góc, phủ cả RÌA ảnh.
4. `python3 calibrate_fisheye.py calibrate --square 0.025 --imgs calib_imgs` (thay 0.025 bằng cạnh ô đo được).
5. `python3 calibrate_fisheye.py check` xem ảnh trước/sau khử méo (đường thẳng phải thẳng). RMS nên < 1 px.
Chưa có `calib_fisheye.npz` thì chương trình dùng K ước lượng từ FOV và đặt cờ CALIBRATED=0:
FC PHẢI bỏ qua gói thiếu cờ này (mô phỏng cho thấy sai z cỡ 10 cm ở 0.5 m).

## Giao thức (little-endian)
`A5 5A | type=1 | flags | seq u16 | t_ms u32 | age_ms u16 | x,y,z float32 | reproj u16 (0.01 px) | id u16 | CRC16`
Hệ toạ độ gửi đi: body FRD (x tiến, y phải, z xuống) theo `CAM_TO_BODY`; kiểm tra lại dấu với lắp đặt thật.
FC: gating innovation, R = (σu·z/f)² + sàn, bù trễ bằng `age_ms`, bù nghiêng bằng roll/pitch.

## Đã / chưa kiểm chứng
Đã chạy (OpenCV 5.0.0, ảnh mô phỏng): giao thức, pipeline, hiệu chuẩn mắt cá, main.py với ảnh tĩnh, parser C (gcc).
CHƯA chạy: picamera2, camera thật, UART thật, STM32, Kalman phía FC, OpenCV 4.x trên Pi.
Giới hạn thấy trong mô phỏng (640x480, f≈230 px): tin cậy tới ~1.0 m; ở 1.5 m mất ~50% khung (~2 px/ô).
Muốn bắt xa hơn: tăng độ phân giải, hoặc dùng marker lớn hơn.
