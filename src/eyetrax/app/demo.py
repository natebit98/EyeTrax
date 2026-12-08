import os
import threading
import time

import cv2
import numpy as np

from eyetrax.calibration import (
    run_5_point_calibration,
    run_9_point_calibration,
    run_dense_grid_calibration,
    run_lissajous_calibration,
)
from eyetrax.cli import parse_common_args
from eyetrax.filters import (
    KDESmoother,
    KalmanEMASmoother,
    KalmanSmoother,
    NoSmoother,
    make_kalman,
)
from eyetrax.gaze import GazeEstimator
from eyetrax.serial_bridge import USBSerialGazeOutput
from eyetrax.utils.draw import draw_cursor, make_thumbnail
from eyetrax.utils.screen import get_screen_size
from eyetrax.utils.video import camera, fullscreen, iter_frames


def run_demo():
    args = parse_common_args()

    filter_method = args.filter
    camera_index = args.camera
    calibration_method = args.calibration
    background_path = args.background
    confidence_level = args.confidence
    ema_alpha = args.ema_alpha

    serial_output = None
    serial_port = args.serial_port or os.environ.get("EYETRAX_SERIAL_PORT")
    if serial_port:
        serial_output = USBSerialGazeOutput(port=serial_port, baudrate=args.serial_baud)
        print(f"[demo] Serial gaze output enabled on {serial_output.port} at {args.serial_baud} baud")

    gaze_estimator = GazeEstimator(model_name=args.model)

    if args.model_file and os.path.isfile(args.model_file):
        gaze_estimator.load_model(args.model_file)
        print(f"[demo] Loaded gaze model from {args.model_file}")
    else:
        if calibration_method == "9p":
            run_9_point_calibration(gaze_estimator, camera_index=camera_index)
        elif calibration_method == "5p":
            run_5_point_calibration(gaze_estimator, camera_index=camera_index)
        elif calibration_method == "dense":
            run_dense_grid_calibration(
                gaze_estimator,
                rows=args.grid_rows,
                cols=args.grid_cols,
                margin_ratio=args.grid_margin,
                camera_index=camera_index,
            )
        else:
            run_lissajous_calibration(gaze_estimator, camera_index=camera_index)

    screen_width, screen_height = get_screen_size()

    if filter_method == "kalman":
        kalman = make_kalman()
        smoother = KalmanSmoother(kalman)
        smoother.tune(gaze_estimator, camera_index=camera_index)
    elif filter_method == "kalman_ema":
        kalman = make_kalman()
        smoother = KalmanEMASmoother(kalman, ema_alpha=ema_alpha)
        smoother.tune(gaze_estimator, camera_index=camera_index)
    elif filter_method == "kde":
        kalman = None
        smoother = KDESmoother(screen_width, screen_height, confidence=confidence_level)
    else:
        kalman = None
        smoother = NoSmoother()

    if background_path and os.path.isfile(background_path):
        background = cv2.imread(background_path)
        background = cv2.resize(background, (screen_width, screen_height))
    else:
        background = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)
        background[:] = (50, 50, 50)

    cam_width, cam_height = 320, 240
    BORDER = 2
    MARGIN = 20
    cursor_alpha = 0.0
    cursor_step = 0.05
    target_radius = 15
    target_margin = target_radius + 20
    target_travel_duration = 5.0
    render_interval = 1 / 60
    state_lock = threading.Lock()
    stop_tracking = threading.Event()
    latest = {
        "frame": None,
        "x": None,
        "y": None,
        "blink": True,
        "contours": [],
        "tracking_fps": 0.0,
        "error": None,
    }

    def track_gaze(cap):
        try:
            previous_tracking_time = time.monotonic()
            while not stop_tracking.is_set():
                tracking_start = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if stop_tracking.wait(0.01):
                        break
                    continue

                features, blink_detected = gaze_estimator.extract_features(frame)
                if features is not None and not blink_detected:
                    gaze_point = gaze_estimator.predict(np.array([features]))[0]
                    x, y = map(int, gaze_point)
                    x_pred, y_pred = smoother.step(x, y)
                    contours = smoother.debug.get("contours", [])
                    if serial_output is not None:
                        serial_output.update(x_pred, y_pred)
                else:
                    x_pred = y_pred = None
                    blink_detected = True
                    contours = []
                    if serial_output is not None:
                        serial_output.update(None, None)

                tracking_fps = 1 / max(
                    tracking_start - previous_tracking_time, 1e-6
                )
                previous_tracking_time = tracking_start
                with state_lock:
                    latest.update(
                        frame=frame,
                        x=x_pred,
                        y=y_pred,
                        blink=blink_detected,
                        contours=contours,
                        tracking_fps=tracking_fps,
                    )
        except Exception as exc:
            with state_lock:
                latest["error"] = exc

    with camera(camera_index) as cap, fullscreen("Gaze Estimation"):
        tracking_thread = threading.Thread(
            target=track_gaze,
            args=(cap,),
            daemon=True,
        )
        tracking_thread.start()
        prev_time = time.monotonic()
        demo_start = time.monotonic()

        try:
            while True:
                frame_start = time.monotonic()
                with state_lock:
                    frame = latest["frame"]
                    x_pred = latest["x"]
                    y_pred = latest["y"]
                    blink_detected = latest["blink"]
                    contours = latest["contours"]
                    tracking_fps = latest["tracking_fps"]
                    tracking_error = latest["error"]

                if tracking_error is not None:
                    raise RuntimeError("Gaze tracking failed") from tracking_error

                if frame is None:
                    if cv2.waitKey(1) == 27:
                        break
                    continue

                elapsed = frame_start - prev_time
                prev_time = frame_start
                alpha_step = cursor_step * elapsed * 30
                if x_pred is not None and y_pred is not None and not blink_detected:
                    cursor_alpha = min(cursor_alpha + alpha_step, 1.0)
                else:
                    cursor_alpha = max(cursor_alpha - alpha_step, 0.0)

                canvas = background.copy()

                if filter_method == "kde" and contours:
                    cv2.drawContours(canvas, contours, -1, (15, 182, 242), 5)

                if x_pred is not None and y_pred is not None and cursor_alpha > 0:
                    draw_cursor(canvas, x_pred, y_pred, cursor_alpha)

                travel = (frame_start - demo_start) % (2 * target_travel_duration)
                progress = travel / target_travel_duration
                if progress > 1:
                    progress = 2 - progress
                target_x = target_margin + int(
                    progress * (screen_width - 2 * target_margin)
                )
                target_y = screen_height // 2
                cv2.circle(
                    canvas,
                    (target_x, target_y),
                    target_radius,
                    (0, 255, 0),
                    -1,
                    cv2.LINE_AA,
                )

                thumb = make_thumbnail(frame, size=(cam_width, cam_height), border=BORDER)
                h, w = thumb.shape[:2]
                canvas[-h - MARGIN : -MARGIN, -w - MARGIN : -MARGIN] = thumb

                fps = 1 / max(elapsed, 1e-6)
                cv2.putText(
                    canvas,
                    f"Display: {int(fps)} FPS | Tracking: {int(tracking_fps)} FPS",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                blink_txt = "Blinking" if blink_detected else "Not Blinking"
                blink_clr = (0, 0, 255) if blink_detected else (0, 255, 0)
                cv2.putText(
                    canvas,
                    blink_txt,
                    (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    blink_clr,
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("Gaze Estimation", canvas)
                if cv2.waitKey(1) == 27:
                    break

                remaining = render_interval - (time.monotonic() - frame_start)
                if remaining > 0:
                    time.sleep(remaining)
        finally:
            stop_tracking.set()
            cap.release()
            tracking_thread.join(timeout=2)

    if serial_output is not None:
        serial_output.close()


if __name__ == "__main__":
    run_demo()
