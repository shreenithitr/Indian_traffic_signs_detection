"""
Live Webcam Detection - Indian Traffic Signs
Uses trained YOLOv8 model for real-time detection
"""

import cv2
import time
import argparse
import torch
from pathlib import Path
from ultralytics import YOLO
from collections import deque


# Color palette per class index (BGR)
COLORS = [
    (0, 0, 220),    # Stop - red
    (0, 165, 255),  # Give Way - orange
    (0, 0, 180),    # No Entry - dark red
    (0, 200, 255),  # Speed limits - yellow
    (0, 200, 255), (0, 200, 255), (0, 200, 255), (0, 200, 255),
    (0, 200, 255), (0, 200, 255), (0, 200, 255), (0, 200, 255),
    (180, 0, 0),    # No Parking - blue
    (180, 0, 0),    # No Stopping
    (180, 0, 0),    # No Horn
    (180, 0, 0),    # No U-Turn
    (180, 0, 0),    # No Left Turn
    (180, 0, 0),    # No Right Turn
    (180, 0, 0),    # No Overtaking
    (0, 180, 0),    # One Way - green
    (0, 180, 0),    # Keep Left
    (0, 180, 0),    # Keep Right
    (255, 100, 0),  # Pedestrian Crossing
    (255, 100, 0),  # School Zone
    (255, 100, 0),  # Hospital Zone
    (0, 255, 200),  # Roundabout
    (0, 180, 0),    # Turn Left
    (0, 180, 0),    # Turn Right
    (0, 180, 0),    # Go Straight
    (0, 100, 255),  # Road Narrows
    (0, 100, 255),  # Slippery Road
    (0, 100, 255),  # Hump
    (0, 100, 255),  # Falling Rocks
    (0, 100, 255),  # Cattle
    (0, 100, 255),  # Cycle Crossing
    (0, 100, 255),  # Railway Crossing
    (0, 100, 255),  # Traffic Light Ahead
]


def get_color(class_id: int) -> tuple:
    return COLORS[class_id % len(COLORS)]


def draw_detection(frame, box, label: str, conf: float, class_id: int):
    x1, y1, x2, y2 = map(int, box)
    color = get_color(class_id)

    # Box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    text = f"{label} {conf:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(frame, fps: float, detection_count: int, conf_thresh: float):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (260, 90), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)
    cv2.putText(frame, f"Signs: {detection_count}", (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
    cv2.putText(frame, f"Conf: {conf_thresh:.0%}  [+/-] adjust", (10, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(frame, "Q: quit  S: screenshot  P: pause", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)


def run_detection(
    weights: str,
    camera_id: int = 0,
    conf: float = 0.60,   # 60% confidence = accurate detections only
    iou: float = 0.4,
    imgsz: int = 640,
    show_labels: bool = True,
):
    weights_path = Path(weights)
    if not weights_path.exists():
        print(f"[✗] Weights not found: {weights}")
        print("    Train first: python train.py")
        print("    Or use pretrained: python detect_live.py --weights yolov8n.pt")
        return

    print(f"[✓] Loading model: {weights}")
    model = YOLO(str(weights_path))
    class_names = model.names
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[✓] Using device: {'GPU (CUDA)' if device == 0 else 'CPU'}")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[✗] Cannot open camera {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print(f"[✓] Camera opened (press Q to quit)")
    print(f"    Controls: S=screenshot, P=pause, +/-=confidence threshold")

    fps_buffer = deque(maxlen=30)
    prev_time = time.time()
    paused = False
    screenshot_count = 0
    frame = None  # holds last frame so pause works correctly

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[✗] Frame capture failed")
                break

            # Inference
            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                verbose=False,
                device=device,
            )[0]

            # Draw detections
            detection_count = 0
            if results.boxes is not None:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    if confidence < conf:   # skip low confidence
                        continue
                    label = class_names[cls_id] if show_labels else str(cls_id)
                    draw_detection(frame, box.xyxy[0], label, confidence, cls_id)
                    detection_count += 1

            # FPS
            now = time.time()
            fps_buffer.append(1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            fps = sum(fps_buffer) / len(fps_buffer)

            draw_hud(frame, fps, detection_count, conf)

        if frame is None:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            continue

        cv2.imshow("Indian Traffic Sign Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
            print("[P] Paused" if paused else "[P] Resumed")
        elif key == ord("s"):
            fname = f"screenshot_{screenshot_count:03d}.jpg"
            cv2.imwrite(fname, frame)
            screenshot_count += 1
            print(f"[S] Saved {fname}")
        elif key == ord("+") or key == ord("="):
            conf = min(conf + 0.05, 0.95)
            print(f"[+] Confidence threshold: {conf:.0%}")
        elif key == ord("-"):
            conf = max(conf - 0.05, 0.10)
            print(f"[-] Confidence threshold: {conf:.0%}")

    cap.release()
    cv2.destroyAllWindows()
    print("[✓] Detection stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Indian Traffic Sign Detection")
    parser.add_argument("--weights", default="runs/detect/indian_signs/weights/best.pt",
                        help="Path to trained YOLOv8 weights (.pt)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0 = built-in webcam)")
    parser.add_argument("--conf", type=float, default=0.60,
                        help="Confidence threshold (default: 0.60)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="IoU threshold for NMS (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--no-labels", action="store_true",
                        help="Hide class labels on detections")
    args = parser.parse_args()

    run_detection(
        weights=args.weights,
        camera_id=args.camera,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        show_labels=not args.no_labels,
    )
