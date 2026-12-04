import cv2
import numpy as np
import threading
import time
import os

from flask import Flask, Response, jsonify, render_template_string
from picamera2 import Picamera2

# ==========================================
# CONFIGURATION
# ==========================================

CHECKERBOARD = (8, 6)       # Inner corners (9x7 squares)
SQUARE_SIZE = 25.0          # mm
IMAGE_SIZE = (1280, 720)
STREAM_SIZE = (640, 360)    # Downscaled size for smooth MJPEG streaming
MIN_IMAGES = 15             # Recommended minimum for 160-degree fisheye

HOST = "0.0.0.0"
PORT = 5000

SAVE_DIR = "calib_images_fisheye"
os.makedirs(SAVE_DIR, exist_ok=True)

# Object points of chessboard
objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    np.float32
)

objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0],
    0:CHECKERBOARD[1]
].T.reshape(-1, 2) * SQUARE_SIZE

objpoints = []
imgpoints = []

# ==========================================
# CAMERA INITIALIZATION
# ==========================================

picam2 = Picamera2()

config = picam2.create_video_configuration(
    main={
        "size": IMAGE_SIZE,
        "format": "RGB888"
    },
    buffer_count=4
)

picam2.configure(config)
picam2.start()

time.sleep(2)

# ==========================================
# SHARED DATA
# ==========================================

lock = threading.Lock()

latest_frame = None
latest_display = None
latest_found = False

# ==========================================
# CAMERA PROCESSING THREAD (FAST PREVIEW)
# ==========================================

def camera_thread():

    global latest_frame
    global latest_display
    global latest_found

    while True:

        frame = picam2.capture_array()

        # Resize for fast preview & lightweight chessboard check
        display = cv2.resize(frame, STREAM_SIZE)
        gray_small = cv2.cvtColor(display, cv2.COLOR_RGB2GRAY)

        found, corners_small = cv2.findChessboardCorners(
            gray_small,
            CHECKERBOARD,
            flags=(
                cv2.CALIB_CB_ADAPTIVE_THRESH |
                cv2.CALIB_CB_FAST_CHECK |
                cv2.CALIB_CB_NORMALIZE_IMAGE
            )
        )

        if found:
            cv2.drawChessboardCorners(
                display,
                CHECKERBOARD,
                corners_small,
                found
            )
            cv2.putText(
                display,
                "CHESSBOARD DETECTED",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        else:
            cv2.putText(
                display,
                "SEARCHING CHESSBOARD...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 100, 0),
                2
            )

        with lock:
            latest_frame = frame
            latest_display = display
            latest_found = found

        time.sleep(0.01)


# ==========================================
# FLASK
# ==========================================

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>PiCam Fisheye Calibration</title>

    <style>
        body {
            background: #151923;
            color: white;
            font-family: Arial;
            text-align: center;
            margin: 20px;
        }

        h2 {
            color: #36c5f0;
        }

        img {
            width: 90%;
            max-width: 900px;
            border: 2px solid #36c5f0;
            border-radius: 8px;
        }

        button {
            padding: 13px 25px;
            margin: 10px;
            border: none;
            border-radius: 6px;
            font-size: 16px;
            cursor: pointer;
            color: white;
        }

        .save { background: #168b58; }
        .calibrate { background: #1769aa; }
        .reset { background: #b34a4a; }

        #status {
            margin: 15px;
            font-size: 17px;
        }

        pre {
            background: #242b38;
            padding: 15px;
            text-align: left;
            display: inline-block;
            max-width: 90%;
            overflow-x: auto;
        }
    </style>
</head>

<body>

<h2>Raspberry Pi Fisheye Camera Calibration (160&deg;)</h2>

<p>Capture: 1280 x 720 | Stream: 640 x 360 | Inner Corners: 8 x 6 | Min Images: 15</p>

<img src="/video_feed">

<div id="status">Connecting camera...</div>

<button class="save" onclick="saveImage()">
    SAVE CALIBRATION IMAGE
</button>

<button class="calibrate" onclick="calibrate()">
    CALIBRATE FISHEYE
</button>

<button class="reset" onclick="resetData()">
    RESET
</button>

<h3>Calibration Result</h3>

<pre id="result">Waiting...</pre>

<script>

async function saveImage() {

    document.getElementById("status").innerText = "Processing high-res corners...";

    let response = await fetch("/capture", {
        method: "POST"
    });

    let data = await response.json();

    document.getElementById("status").innerText = data.message;
}

async function calibrate() {

    document.getElementById("result").innerText = "Calculating Fisheye parameters...";

    let response = await fetch("/calibrate", {
        method: "POST"
    });

    let data = await response.json();

    document.getElementById("result").innerText =
        JSON.stringify(data, null, 2);

}

async function resetData() {

    let response = await fetch("/reset", {
        method: "POST"
    });

    let data = await response.json();

    document.getElementById("status").innerText = data.message;
    document.getElementById("result").innerText = "Waiting...";
}

async function updateStatus() {

    try {

        let response = await fetch("/status");
        let data = await response.json();

        document.getElementById("status").innerText =
            "Chessboard: " +
            (data.detected ? "DETECTED" : "NOT DETECTED") +
            " | Saved images: " + data.count;

    } catch(e) {}

}

setInterval(updateStatus, 1000);

</script>

</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


# ==========================================
# MJPEG STREAMING
# ==========================================

def generate_frames():

    while True:

        with lock:
            if latest_display is None:
                frame = None
            else:
                frame = latest_display.copy()

        if frame is None:
            time.sleep(0.05)
            continue

        # OpenCV imencode expects BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        ret, buffer = cv2.imencode(
            ".jpg",
            frame_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 70]
        )

        if ret:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                buffer.tobytes() +
                b"\r\n"
            )

        # Cap stream at ~30 FPS to prevent CPU & network saturation
        time.sleep(0.033)


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================
# CAPTURE CALIBRATION IMAGE (HIGH ACCURACY)
# ==========================================

@app.route("/capture", methods=["POST"])
def capture():

    global objpoints
    global imgpoints

    with lock:
        if latest_frame is None:
            return jsonify({
                "success": False,
                "message": "Camera frame not ready!"
            })
        frame = latest_frame.copy()

    # Run high-accuracy corner detection on full 1280x720 image
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    found, corners = cv2.findChessboardCornersSB(
        gray,
        CHECKERBOARD,
        flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    )

    if not found or corners is None:
        return jsonify({
            "success": False,
            "message": "Chessboard not detected clearly on full-res image! Hold steady."
        })

    with lock:
        imgpoints.append(corners)
        objpoints.append(objp.copy())
        count = len(objpoints)

    cv2.imwrite(
        f"{SAVE_DIR}/calib_{count:02d}.png",
        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    )

    return jsonify({
        "success": True,
        "message": f"Saved high-res image {count}"
    })


# ==========================================
# FISHEYE CAMERA CALIBRATION
# ==========================================

@app.route("/calibrate", methods=["POST"])
def calibrate():

    with lock:
        if len(objpoints) < MIN_IMAGES:
            return jsonify({
                "success": False,
                "error": f"Need at least {MIN_IMAGES} images for fisheye!"
            })

        # Fisheye model requires (1, N, 3) and (1, N, 2) arrays in float64
        objects = [p.reshape(1, -1, 3).astype(np.float64) for p in objpoints]
        images = [p.reshape(1, -1, 2).astype(np.float64) for p in imgpoints]

    K = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)
    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(len(objects))]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(len(objects))]

    calibration_flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC |
        cv2.fisheye.CALIB_CHECK_COND |
        cv2.fisheye.CALIB_FIX_SKEW
    )

    try:
        ret, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            objects,
            images,
            IMAGE_SIZE,
            K,
            D,
            rvecs,
            tvecs,
            calibration_flags,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
        )
    except cv2.error as e:
        return jsonify({
            "success": False,
            "error": "Ill-conditioned matrix! Có ảnh bàn cờ bị nghiêng quá gắt hoặc trùng góc. Hãy Reset và chụp lại đều hơn.",
            "detail": str(e)
        })

    np.savez(
        "camera_calibration_fisheye.npz",
        camera_matrix=K,
        dist_coeffs=D,
        image_size=IMAGE_SIZE,
        model="fisheye"
    )

    return jsonify({
        "success": True,
        "model": "fisheye",
        "RMS_error_pixel": float(ret),
        "camera_matrix": K.tolist(),
        "dist_coeffs": D.tolist(),
        "saved_file": "camera_calibration_fisheye.npz"
    })


# ==========================================
# STATUS / RESET
# ==========================================

@app.route("/status")
def status():

    with lock:
        return jsonify({
            "detected": bool(latest_found),
            "count": len(objpoints)
        })


@app.route("/reset", methods=["POST"])
def reset():

    global objpoints, imgpoints

    with lock:
        objpoints.clear()
        imgpoints.clear()

    return jsonify({
        "message": "Calibration data reset!"
    })


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    thread = threading.Thread(
        target=camera_thread,
        daemon=True
    )

    thread.start()

    print("================================")
    print("PiCam Fisheye Calibration Server")
    print(f"http://0.0.0.0:{PORT}")
    print("================================")

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False
    )
