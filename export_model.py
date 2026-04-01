"""
Export trained YOLOv8 model to various formats for deployment
Supported: ONNX, TorchScript, TFLite, CoreML, etc.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def export_model(weights, formats, imgsz=640):
    weights_path = Path(weights)
    if not weights_path.exists():
        print(f"[✗] Weights not found: {weights}")
        return

    model = YOLO(str(weights_path))

    print(f"\n{'='*50}")
    print("  YOLOv8 Model Export")
    print(f"{'='*50}")
    print(f"Input:  {weights}")
    print(f"Output formats: {', '.join(formats)}")
    print(f"Image size: {imgsz}")
    print(f"{'='*50}\n")

    for fmt in formats:
        print(f"Exporting to {fmt.upper()}...")
        try:
            exported = model.export(format=fmt, imgsz=imgsz)
            print(f"[✓] Saved: {exported}")
        except Exception as e:
            print(f"[✗] Failed ({fmt}): {e}")

    print(f"\n{'='*50}")
    print("  Export Complete")
    print(f"{'='*50}")
    print("\nUsage examples:")
    print("  ONNX (Python/C#/Go):    onnxruntime inference.onnx")
    print("  TFLite (Mobile):        TensorFlow Lite interpreter")
    print("  TorchScript (Production): torch.jit.load('model.torchscript')")
    print("  CoreML (iOS):           CoreML Tools for iOS deployment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv8 model")
    parser.add_argument("--weights", default="runs/detect/indian_signs/weights/best.pt")
    parser.add_argument("--formats", nargs="+", default=["onnx"],
                        choices=["onnx", "torchscript", "tflite", "coreml", "tfjs",
                                 "paddle", "ncnn", "openvino"])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    export_model(args.weights, args.formats, args.imgsz)
