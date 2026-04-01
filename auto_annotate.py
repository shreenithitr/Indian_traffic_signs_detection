"""
Annotate collected images using SAM2 (Segment Anything 2) + Grounding DINO
for semi-automatic traffic sign annotation in YOLO format

Requirements:
    pip install segment-anything groundingdino
    Download SAM2 + Grounding DINO weights separately
"""

import cv2
import numpy as np
from pathlib import Path
import argparse


SAM2_CHECKPOINT = "./sam2/sam2.1_b.pt"
GROUNDING_DINO_CHECKPOINT = "./grounding_dino/grounding_dino_swint_ogc.pkl"
GROUNDING_DINO_CONFIG = "GroundingDINO_SwinT_OGC.cfg.py"

DEVICE = "cuda"


def load_models():
    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from grounding_dino.grounding_dino_factory import grounding_dino_factory
    except ImportError as e:
        print(f"[✗] Missing dependencies: {e}")
        print("    pip install segment-anything groundingdino")
        return None, None

    print("[✓] Loading SAM2...")
    sam2_model = build_sam2(
        "sam2.1_hiera_l.yaml", "sam2.1_hiera_l.pt", device=DEVICE,
        applies_postprocessing=False
    )
    sam2_predictor = SAM2AutomaticMaskGenerator(sam2_model)

    print("[✓] Loading Grounding DINO...")
    dino_config = GROUNDING_DINO_CONFIG
    dino_model = grounding_dino_factory(dino_config, GROUNDING_DINO_CHECKPOINT, device=DEVICE)
    print("[✓] Models loaded!")
    return sam2_predictor, dino_model


def annotate_with_sam(image_path, output_dir, class_names, sam2, dino):
    img = cv2.imread(str(image_path))
    if img is None:
        return

    results_dir = Path(output_dir) / "annotated"
    results_dir.mkdir(parents=True, exist_ok=True)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    annotated_img = img.copy()

    all_detections = {}

    for cls_name in class_names:
        try:
            detections = dino.predict_with_classes(
                image=img_rgb,
                classes=[cls_name],
                box_threshold=0.3,
                nms_threshold=0.5,
            )
            if detections and len(detections) > 0:
                boxes = detections.xyxy
                scores = detections.confidence

                for i, (box, score) in enumerate(zip(boxes, scores)):
                    x1, y1, x2, y2 = map(int, box)
                    color = (0, 255 - i * 20, 100 + i * 20)
                    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                    label = f"{cls_name} {score:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(annotated_img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
                    cv2.putText(annotated_img, label, (x1 + 3, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    all_detections.setdefault(cls_name, []).append((x1, y1, x2, y2))

        except Exception as e:
            continue

    fname = Path(image_path).stem
    cv2.imwrite(str(results_dir / f"{fname}_annotated.jpg"), annotated_img)
    print(f"  [✓] Annotated: {fname} ({sum(len(v) for v in all_detections.values())} detections)")

    if all_detections:
        label_path = Path(output_dir) / "labels" / f"{fname}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)

        h, w = img.shape[:2]
        with open(label_path, "w") as f:
            for cls_idx, (cls_name, boxes) in enumerate(all_detections.items()):
                for x1, y1, x2, y2 in boxes:
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    f.write(f"{cls_idx} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semi-automatic traffic sign annotation")
    parser.add_argument("--input", default="custom_data/images",
                        help="Folder with images to annotate")
    parser.add_argument("--output", default="custom_data",
                        help="Output folder for labels")
    args = parser.parse_args()

    sam2, dino = load_models()
    if sam2 is None:
        exit(1)

    CLASS_NAMES = [
        "Stop", "Give Way", "No Entry", "Speed Limit Sign",
        "No Parking", "No U-Turn", "No Left Turn", "No Right Turn",
        "Pedestrian Crossing", "School Zone", "Hospital Zone",
        "One Way", "Keep Left", "Keep Right", "Roundabout",
        "Turn Left", "Turn Right", "Go Straight", "Traffic Light",
        "Railway Crossing", "Cattle Crossing", "Slippery Road",
    ]

    input_dir = Path(args.input)
    if not input_dir.exists():
        print(f"[✗] Input folder not found: {input_dir}")
        exit(1)

    image_files = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
    print(f"[✓] Found {len(image_files)} images to annotate")

    for img_path in image_files:
        annotate_with_sam(img_path, args.output, CLASS_NAMES, sam2, dino)

    print(f"\n[✓] Annotation complete! Labels saved to: {args.output}/labels/")
    print("[!] Review and correct labels before adding to training dataset")
