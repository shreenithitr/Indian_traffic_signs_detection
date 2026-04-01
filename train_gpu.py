import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import torch
torch.cuda.empty_cache()

from ultralytics import YOLO
from pathlib import Path
from collections import Counter

# ── Dataset analysis ──────────────────────────────────────
label_dir = Path("dataset/labels/train")
class_counts = Counter()
for f in label_dir.glob("*.txt"):
    for line in f.read_text(errors="ignore").splitlines():
        if line.strip():
            class_counts[int(line.split()[0])] += 1

total = sum(class_counts.values())
num_classes = len(class_counts)
avg = total / max(num_classes, 1)

print("=" * 55)
print("  Indian Traffic Sign Detection - GPU Training")
print("=" * 55)
print(f"  GPU      : {torch.cuda.get_device_name(0)}")
print(f"  VRAM     : {round(torch.cuda.get_device_properties(0).total_memory/1024**3,1)} GB")
print(f"  Classes  : {num_classes}")
print(f"  Avg/class: {avg:.0f} images  (Min:{min(class_counts.values())}  Max:{max(class_counts.values())})")
print(f"  NOTE     : Small dataset — using heavy augmentation")
print("=" * 55)

data_yaml = str(Path("data.yaml").resolve())
assert Path(data_yaml).exists(), "data.yaml not found!"

# Use yolov8s for better accuracy on small dataset
model = YOLO("yolov8s.pt")

model.train(
    data=data_yaml,
    epochs=200,           # more epochs needed for small dataset
    imgsz=640,            # full resolution to see sign details
    batch=8,
    device=0,
    name="indian_signs",
    project=str(Path("runs/detect").resolve()),
    workers=0,
    cache=False,
    patience=50,          # high patience — small dataset needs more time
    amp=True,
    plots=True,
    save=True,
    save_period=20,
    exist_ok=True,

    # ── Augmentation (critical for small dataset) ──────────
    hsv_h=0.02,           # color hue shift
    hsv_s=0.7,            # saturation
    hsv_v=0.4,            # brightness variation (day/night)
    degrees=10.0,         # slight rotation
    translate=0.1,
    scale=0.5,            # zoom in/out
    shear=2.0,            # slight shear
    perspective=0.0001,
    flipud=0.0,           # NO vertical flip
    fliplr=0.0,           # NO horizontal flip (directional signs)
    mosaic=1.0,           # mosaic augmentation
    mixup=0.2,            # mix images
    copy_paste=0.2,       # copy-paste augmentation
    erasing=0.3,          # random erasing (simulates occlusion)

    # ── Optimizer ─────────────────────────────────────────
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=5,
    warmup_bias_lr=0.1,

    # ── Loss weights ──────────────────────────────────────
    box=7.5,
    cls=1.5,              # higher cls loss = better class separation
    dfl=1.5,
    label_smoothing=0.1,  # prevents overconfidence on wrong labels
)

# ── Find and report weights ────────────────────────────────
print("\n" + "=" * 55)
best = Path("runs/detect/indian_signs/weights/best.pt")
if best.exists():
    print(f"[✓] Training complete!")
    print(f"[✓] Best weights saved at:")
    print(f"    {best.resolve()}")
    print(f"\n[→] Run live detection:")
    print(f"    py detect_live.py --weights \"{best.resolve()}\" --conf 0.6")
else:
    print("[!] Searching for weights...")
    for pt in Path(".").rglob("best.pt"):
        print(f"[✓] Found: {pt.resolve()}")
        print(f"[→] py detect_live.py --weights \"{pt.resolve()}\" --conf 0.6")
print("=" * 55)
