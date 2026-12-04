
import cv2
import numpy as np
import time
import threading

from flask import Flask, Response, jsonify
from picamera2 import Picamera2

# ==========================================
# CONFIGURATION
# ==========================================

WIDTH = 1280
HEIGHT = 720

MARKER_LENGTH = 0.20  # meters

# Camera calibration
CALIB_FILE = "camera_calibration.npz"

# ArUco dictionary
ARUCO_DICT = cv2.aruco.DICT_5X5_250

# ==========================================
# LOAD CAMERA CALIBRATION
# ==========================================

calib = np.load(CALIB_FILE)

camera_matrix = calib["camera_matrix"].astype(np.float64)
dist_coeffs = calib["dist_coeffs"].astype(np.float64)

print("Camera Matrix:")
print(camera_matrix)

print("Distortion:")
print(dist_coeffs)

# ==========================================
# ARUCO DETECTOR
# ==========================================

aruco_dict = cv2.aruco.getPredefinedDictionary(
    ARUCO_DICT
)

parameters = cv2.aruco.DetectorParameters()

parameters.adaptiveThreshWinSizeMin = 3
parameters.adaptiveThreshWinSizeMax = 23
parameters.adaptiveThreshWinSizeStep = 10

parameters.minMarkerPerimeterRate = 0.02
parameters.maxMarkerPerimeterRate = 4.0

detector = cv2.aruco.ArucoDetector(
    aruco_dict,
    parameters
)

# ==========================================
# 3D MARKER POINTS
# ==========================================

half = MARKER_LENGTH / 2

obj_points = np.array([
    [-half,  half, 0],
    [ half,  half, 0],
    [ half, -half, 0],
    [-half, -half, 0]
], dtype=np.float32)

# ==========================================
# PICAMERA2
# ==========================================

picam2 = Picamera2()

config = picam2.create_video_configuration(
    main={
        "size": (WIDTH, HEIGHT),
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

app = Flask(__name__)

lock = threading.Lock()

latest_frame = None
latest_ids = []
latest_fps = 0.0

# ==========================================
# CAMERA PROCESSING
# ==========================================

def camera_thread():

    global latest_frame
    global latest_ids
    global latest_fps

    previous_time = time.time()

    while True:

        frame = picam2.capture_array()

        # RGB -> Gray
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2GRAY
        )

        # Detect ArUco
        corners, ids, rejected = detector.detectMarkers(
            gray
        )

        display = frame.copy()

        detected_ids = []

        if ids is not None:

            cv2.aruco.drawDetectedMarkers(
                display,
                corners,
                ids
            )

            for i in range(len(ids)):

                marker_id = int(ids[i][0])

                detected_ids.append(marker_id)

                img_points = corners[i][0].astype(
                    np.float32
                )

                # Pose estimation
                success, rvec, tvec = cv2.solvePnP(
                    obj_points,
                    img_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if not success:
                    continue

                x = float(tvec[0][0])
                y = float(tvec[1][0])
                z = float(tvec[2][0])

                distance = np.linalg.norm(tvec)

                # Draw coordinate axes
                cv2.drawFrameAxes(
                    display,
                    camera_matrix,
                    dist_coeffs,
                    rvec,
                    tvec,
                    0.10
                )

                # Marker information
                center = np.mean(
                    img_points,
                    axis=0
                ).astype(int)

                cv2.putText(
                    display,
                    f"ID: {marker_id}",
                    (center[0] - 60, center[1] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display,
                    f"X:{x:.2f} Y:{y:.2f} Z:{z:.2f}m",
                    (center[0] - 60, center[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    display,
                    f"Distance: {distance:.2f}m",
                    (center[0] - 60, center[1] + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

        # FPS
        current_time = time.time()

        dt = current_time - previous_time

        fps = 1.0 / dt if dt > 0 else 0

        previous_time = current_time

        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if ids is None:
            cv2.putText(
                display,
                "NO ARUCO DETECTED",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # Save shared frame
        with lock:

            latest_frame = display.copy()
            latest_ids = detected_ids
            latest_fps = fps


# ==========================================
# FLASK STREAM
# ==========================================

def generate_frames():

    while True:

        with lock:

            if latest_frame is None:
                continue

            frame = latest_frame.copy()

        frame_bgr = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2BGR
        )

        ret, buffer = cv2.imencode(
            ".jpg",
            frame_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not ret:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.route("/")
def index():

    return """
    <html>
    <head>
        <title>UAV ArUco Detection</title>

        <style>
            body {
                background: #151923;
                color: white;
                font-family: Arial;
                text-align: center;
            }

            h2 {
                color: #36c5f0;
            }

            img {
                width: 90%;
                max-width: 1100px;
                border: 2px solid #36c5f0;
                border-radius: 8px;
            }

            .info {
                font-size: 18px;
                margin: 15px;
            }
        </style>
    </head>

    <body>

        <h2>Raspberry Pi ArUco Detection</h2>

        <p>IMX708 | 1280x720 | DICT_5X5_250</p>

        <img src="/video_feed">

        <div class="info" id="info">
            Waiting...
        </div>

        <script>
            async function updateStatus() {
                try {
                    let r = await fetch("/status");
                    let d = await r.json();

                    document.getElementById("info").innerHTML =
                        "Detected IDs: " + d.ids.join(", ") +
                        " | FPS: " + d.fps.toFixed(1);

                } catch(e) {}
            }

            setInterval(updateStatus, 1000);
        </script>

    </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/status")
def status():

    with lock:

        return jsonify({
            "ids": latest_ids,
            "fps": latest_fps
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
    print("UAV ArUco Detection")
    print("http://0.0.0.0:5000")
    print("================================")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )
