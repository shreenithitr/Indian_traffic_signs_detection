"""
Detect traffic signs in a VIDEO FILE using trained YOLOv8 model
"""

import cv2
import time
import argparse
import torch
from pathlib import Path
from ultralytics import YOLO


COLORS = [
    (0, 0, 220),    # Stop
    (0, 165, 255),  # Give Way
    (0, 0, 180),    # No Entry
    (0, 200, 255),  # Speed limits
    (0, 200, 255), (0, 200, 255), (0, 200, 255), (0, 200, 255),
    (0, 200, 255), (0, 200, 255), (0, 200, 255), (0, 200, 255),
    (180, 0, 0),    # No Parking
    (180, 0, 0),    # No Stopping
    (180, 0, 0),    # No Horn
    (180, 0, 0),    # No U-Turn
    (180, 0, 0),    # No Left Turn
    (180, 0, 0),    # No Right Turn
    (180, 0, 0),    # No Overtaking
    (0, 180, 0),    # One Way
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


def draw_box(frame, box, label, conf, cls_id):
    x1, y1, x2, y2 = map(int, box)
    color = COLORS[cls_id % len(COLORS)]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {conf:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def process_video(weights, video_path, output_path, conf, iou, imgsz, speed):
    weights_path = Path(weights)
    if not weights_path.exists():
        print(f"[✗] Weights not found: {weights}")
        return

    model = YOLO(str(weights_path))
    class_names = model.names
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[✓] Model: {weights} | Device: {'GPU' if device == 0 else 'CPU'}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[✗] Cannot open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[✓] Video: {video_path} | {width}x{height} @ {fps:.0f}fps | {total_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"[✗] Cannot create output video: {output_path}")
        return

    print(f"[✓] Output: {output_path}")
    print("Processing... Press Q to stop")

    frame_idx = 0
    detections_total = 0
    prev_time = time.time()
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            results = model.predict(
                source=frame, conf=conf, iou=iou, imgsz=imgsz,
                verbose=False, device=device
            )[0]

            det_count = 0
            if results.boxes is not None:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    label = class_names[cls_id]
                    draw_box(frame, box.xyxy[0], label, conf_val, cls_id)
                    det_count += 1

            detections_total += det_count

            cv2.rectangle(frame, (0, 0), (280, 70), (20, 20, 20), -1)
            cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1)
            cv2.putText(frame, f"Signs this frame: {det_count}",
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
            cv2.putText(frame, f"Speed: {speed}x",
                        (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

            writer.write(frame)

            if frame_idx % 30 == 0:
                elapsed = time.time() - prev_time
                fps_proc = 30 / elapsed if elapsed > 0 else 0
                eta = (total_frames - frame_idx) / fps_proc if fps_proc > 0 else 0
                print(f"  Progress: {frame_idx}/{total_frames} ({100*frame_idx/total_frames:.1f}%) "
                      f"| ETA: {eta:.0f}s | Signs: {detections_total}")
                prev_time = time.time()

        cv2.imshow("Video Detection", frame)
        key = cv2.waitKey(max(1, int(25 / speed))) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"\n[✓] Done! Processed {frame_idx} frames")
    print(f"    Total detections: {detections_total}")
    print(f"    Output saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect traffic signs in video")
    parser.add_argument("--weights", default="runs/detect/indian_signs/weights/best.pt")
    parser.add_argument("--video", required=True, help="Input video file path")
    parser.add_argument("--output", default="output_detected.mp4", help="Output video path")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    args = parser.parse_args()

    process_video(
        args.weights, args.video, args.output,
        args.conf, args.iou, args.imgsz, args.speed,
    )
