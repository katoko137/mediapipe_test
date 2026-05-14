import argparse
import time

import cv2

from pose_detector import PoseDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediaPipe webcam detection demo.")
    parser.add_argument(
        "--model",
        choices=PoseDetector.SUPPORTED_MODELS,
        default="pose",
        help="MediaPipe model to run. Default: pose",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index. Default: 0",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested camera frame width. Default: 1280",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested camera frame height. Default: 720",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(f"Error: camera index {args.camera} could not be opened.")
        return 1

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    window_name = f"MediaPipe {args.model.title()} Detection"
    previous_time = time.perf_counter()

    try:
        with PoseDetector(model=args.model) as detector:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    print("Error: failed to read a frame from the camera.")
                    return 1

                pose_result = detector.process_frame(frame)

                current_time = time.perf_counter()
                elapsed = current_time - previous_time
                previous_time = current_time
                fps = 1.0 / elapsed if elapsed > 0 else 0.0

                cv2.putText(
                    pose_result.image,
                    f"FPS: {fps:.1f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, pose_result.image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
