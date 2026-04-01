"""
Evaluate trained YOLOv8 model on test set and generate detailed report
"""

import json
import csv
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from ultralytics import YOLO


def load_results_csv(runs_dir):
    csv_path = runs_dir / "results.csv"
    if not csv_path.exists():
        return None

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def plot_training_curves(runs_dir, output_dir):
    csv_path = runs_dir / "results.csv"
    if not csv_path.exists():
        return

    import pandas as pd
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    metrics = [c for c in df.columns if any(m in c for m in ["loss", "mAP", "precision", "recall"])]
    if not metrics:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Indian Traffic Sign Detection - Training Curves", fontsize=14, fontweight="bold")

    x = range(1, len(df) + 1)

    loss_cols = [c for c in df.columns if "loss" in c.lower()]
    if loss_cols:
        ax = axes[0, 0]
        for col in loss_cols:
            ax.plot(x, df[col].astype(float), label=col.strip())
        ax.set_title("Loss")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    map_cols = [c for c in df.columns if "mAP" in c]
    if map_cols:
        ax = axes[0, 1]
        for col in map_cols:
            ax.plot(x, df[col].astype(float), label=col.strip(), linewidth=2)
        ax.set_title("mAP")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    prec_cols = [c for c in df.columns if "precision" in c.lower()]
    if prec_cols:
        ax = axes[1, 0]
        ax.plot(x, df[prec_cols[0]].astype(float), color="green", linewidth=2)
        ax.set_title("Precision")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

    rec_cols = [c for c in df.columns if "recall" in c.lower()]
    if rec_cols:
        ax = axes[1, 1]
        ax.plot(x, df[rec_cols[0]].astype(float), color="orange", linewidth=2)
        ax.set_title("Recall")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = output_dir / "training_curves.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Training curves saved: {plot_path}")


def evaluate_model(weights, data_yaml, output_dir):
    weights_path = Path(weights)
    if not weights_path.exists():
        print(f"[✗] Weights not found: {weights}")
        return

    data_yaml_path = Path(data_yaml)
    if not data_yaml_path.exists():
        print(f"[✗] data.yaml not found: {data_yaml}")
        return

    print(f"\n{'='*55}")
    print("  Indian Traffic Sign Detection - Model Evaluation")
    print(f"{'='*55}\n")

    model = YOLO(str(weights_path))
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Model: {weights}")
    print(f"Device: {'GPU (CUDA)' if device == 0 else 'CPU'}")

    print("\nRunning validation...")
    metrics = model.val(data=str(data_yaml_path), imgsz=640, batch=16, device=device, plots=False)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": str(weights),
        "device": "cuda" if device == 0 else "cpu",
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "fitness": float(metrics.box.fitness),
    }

    json_path = output_dir / "evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Results saved: {json_path}")

    print(f"\n{'─'*40}")
    print("  RESULTS")
    print(f"{'─'*40}")
    print(f"  mAP@0.5:     {results['mAP50']:.4f}  ({results['mAP50']*100:.1f}%)")
    print(f"  mAP@0.5:0.95:{results['mAP50-95']:.4f}  ({results['mAP50-95']*100:.1f}%)")
    print(f"  Precision:   {results['precision']:.4f}  ({results['precision']*100:.1f}%)")
    print(f"  Recall:      {results['recall']:.4f}  ({results['recall']*100:.1f}%)")
    print(f"  Fitness:     {results['fitness']:.4f}")
    print(f"{'─'*40}\n")

    print("Generating training curves...")
    runs_dir = weights_path.parent.parent
    plot_training_curves(runs_dir, output_dir)

    print(f"[✓] Evaluation complete. Results in: {output_dir}/")
    print(f"\nNext steps:")
    print(f"  - Run live detection: python detect_live.py --weights {weights}")
    print(f"  - Export model:        python export_model.py --weights {weights}")
    print(f"  - Detect in video:     python detect_video.py --video road.mp4")


def benchmark_speed(weights, imgsz=640, batch_sizes=[1, 4, 8, 16]):
    weights_path = Path(weights)
    if not weights_path.exists():
        print(f"[✗] Weights not found: {weights}")
        return

    model = YOLO(str(weights_path))
    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*45}")
    print("  Speed Benchmark")
    print(f"{'='*45}")
    print(f"Model: {weights} | Device: {'GPU' if device == 0 else 'CPU'}")
    print(f"Image size: {imgsz}")
    print()

    import cv2
    dummy_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    for bs in batch_sizes:
        batch = [dummy_img.copy() for _ in range(bs)]
        start = time.time()
        _ = model.predict(source=batch, verbose=False, device=device)
        elapsed = time.time() - start
        fps = bs / elapsed
        print(f"  Batch {bs:2d}: {elapsed*1000:.1f}ms total | {fps:.1f} FPS | {1000/fps:.1f}ms/img")

    print(f"{'='*45}\n")


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--weights", default="runs/detect/indian_signs/weights/best.pt")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--output", default="evaluation_results")
    parser.add_argument("--benchmark", action="store_true", help="Run speed benchmark")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_speed(args.weights)
    else:
        evaluate_model(args.weights, args.data, args.output)
