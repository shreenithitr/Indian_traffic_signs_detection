"""
Collect Indian Traffic Sign Images from Webcam
Save frames automatically when signs are visible
"""

import cv2
import os
import time
from pathlib import Path
from datetime import datetime


def collect_images(
    output_dir: str = "custom_data",
    camera_id: int = 0,
    fps_capture: int = 2,
    max_images: int = 500,
    save_key: str = "SPACE",
):
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[✗] Cannot open camera {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    existing = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
    saved_count = existing
    last_save_time = time.time()
    capture_interval = 1.0 / fps_capture
    paused = False
    last_frame = None

    print("=" * 50)
    print("  Indian Traffic Sign - Image Collector")
    print("=" * 50)
    print(f"Output: {images_dir.absolute()}")
    print(f"Existing images: {existing}")
    print(f"Target: {max_images} images")
    print()
    print("Controls:")
    print(f"  {save_key.upper()} = Save frame")
    print("  P = Pause/Resume")
    print("  Q = Quit")
    print("=" * 50)

    while saved_count < max_images + existing:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            last_frame = frame.copy()

        if last_frame is None:
            continue

        display = last_frame.copy()
        h, w = last_frame.shape[:2]

        cv2.rectangle(display, (0, 0), (320, 80), (20, 20, 20), -1)
        cv2.putText(display, f"Saved: {saved_count - existing}/{max_images}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)
        cv2.putText(display, f"Total: {saved_count}",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(display, "SPACE=save  P=pause  Q=quit",
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        if paused:
            cv2.rectangle(display, (w//2 - 60, h//2 - 20), (w//2 + 60, h//2 + 20),
                          (0, 0, 0), -1)
            cv2.putText(display, "PAUSED", (w//2 - 55, h//2 + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

        cv2.imshow("Traffic Sign Collector", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
            print(f"[P] {'Paused' if paused else 'Resumed'}")
        elif key == ord(" ") or key == ord(save_key):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            fname = images_dir / f"sign_{timestamp}.jpg"
            cv2.imwrite(str(fname), last_frame)
            saved_count += 1
            print(f"[+] Saved: {fname.name} ({saved_count - existing}/{max_images})")

        if not paused and (time.time() - last_save_time) >= capture_interval:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            fname = images_dir / f"auto_{timestamp}.jpg"
            cv2.imwrite(str(fname), last_frame)
            saved_count += 1
            last_save_time = time.time()

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[✓] Collection complete! {saved_count - existing} new images saved to {images_dir}")
    print(f"[!] Next: Use LabelImg or CVAT to annotate images in YOLO format")
    print(f"    Then add to dataset/images/train and dataset/labels/train")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect traffic sign images from webcam")
    parser.add_argument("--output", default="custom_data", help="Output directory")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--fps", type=int, default=2, help="Auto-capture FPS")
    parser.add_argument("--max", type=int, default=500, help="Max images to collect")
    args = parser.parse_args()

    collect_images(
        output_dir=args.output,
        camera_id=args.camera,
        fps_capture=args.fps,
        max_images=args.max,
    )
