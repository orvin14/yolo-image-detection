"""Real-time YOLO inference for RPS gestures or playing cards."""
import argparse
import time

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to trained best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    model = YOLO(args.weights)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Tidak dapat membuka kamera indeks {args.camera}")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            start = time.perf_counter()
            result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            elapsed = time.perf_counter() - start
            rendered = result.plot()
            fps = 1.0 / max(elapsed, 1e-9)
            cv2.putText(rendered, f"{fps:.1f} FPS", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("YOLO real-time | q/Esc untuk keluar", rendered)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
