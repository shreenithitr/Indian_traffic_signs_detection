<<<<<<< HEAD
# Indian Traffic Sign Detection using YOLOv8

Real-time Indian traffic sign detection with webcam, video file support, custom data collection, and model evaluation.

## 37 Indian Traffic Sign Classes

**Mandatory Signs**: Stop, Give Way, No Entry, Speed Limits (10-100), No Parking, No Stopping, No Horn, No U-Turn, No Left/Right Turn, No Overtaking, One Way, Keep Left/Right, Turn Left/Right, Go Straight

**Cautionary Signs**: Pedestrian Crossing, School Zone, Hospital Zone, Road Narrows, Slippery Road, Hump/Rough Road, Falling Rocks, Cattle Crossing, Cycle Crossing, Railway Crossing, Traffic Light Ahead, Roundabout

---

## Quick Start

```bash
# 1. Install all dependencies
pip install -r requirements.txt

# 2. Setup dataset
python setup.py

# 3. Get dataset (Roboflow API key required - FREE)
python dataset_prep.py

# 4. Train
python train.py --model n --epochs 100

# 5. Detect via webcam
python detect_live.py
```

---

## Project Files

| File | Purpose |
|------|---------|
| `setup.py` | Complete project setup & environment check |
| `dataset_prep.py` | Download/extract dataset from Roboflow |
| `train.py` | Train YOLOv8 model |
| `detect_live.py` | Real-time webcam detection |
| `detect_video.py` | Detect signs in video files |
| `collect_images.py` | Collect custom sign images |
| `auto_annotate.py` | Semi-automatic annotation (SAM2 + Grounding DINO) |
| `evaluate.py` | Model evaluation & training curves |
| `export_model.py` | Export to ONNX/TFLite/TorchScript |
| `data.yaml` | Dataset configuration (37 classes) |

---

## Detailed Usage

### Setup
```bash
# Full setup with environment check
python setup.py
```

### Dataset
```bash
# Interactive dataset download
python dataset_prep.py

# Get free Roboflow API key: https://app.roboflow.com/settings/api
# Or manually download from: https://universe.roboflow.com
```

### Training
```bash
# Nano model (fastest, CPU-friendly)
python train.py --model n --epochs 100 --batch 16

# Small model (better accuracy)
python train.py --model s --epochs 150 --batch 8

# Medium model (high accuracy)
python train.py --model m --epochs 100 --batch 4

# Resume interrupted training
python train.py --resume

# Custom image size
python train.py --model n --epochs 100 --imgsz 416
```

### Live Detection
```bash
# Default webcam
python detect_live.py

# External camera
python detect_live.py --camera 1

# Higher confidence threshold
python detect_live.py --conf 0.6

# Custom weights
python detect_live.py --weights runs/detect/indian_signs/weights/best.pt
```

### Video Detection
```bash
# Process video file
python detect_video.py --video road_trip.mp4 --output detected_output.mp4

# Faster processing
python detect_video.py --video road_trip.mp4 --speed 2

# Custom confidence
python detect_video.py --video road_trip.mp4 --conf 0.5
```

### Collect Custom Data
```bash
# Collect sign images automatically (2 fps)
python collect_images.py

# Collect faster (5 fps), up to 1000 images
python collect_images.py --fps 5 --max 1000

# Use different camera
python collect_images.py --camera 1
```

### Model Evaluation
```bash
# Full evaluation with metrics
python evaluate.py --weights runs/detect/indian_signs/weights/best.pt

# Speed benchmark
python evaluate.py --benchmark

# Results saved to: evaluation_results/
```

### Export Model
```bash
# Export to ONNX (Python/C#/Go deployment)
python export_model.py --formats onnx

# Export to TFLite (Mobile/Android)
python export_model.py --formats tflite

# Export to multiple formats
python export_model.py --formats onnx torchscript tflite
```

---

## Live Detection Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `P` | Pause/Resume |
| `S` | Save screenshot |
| `+` | Increase confidence |
| `-` | Decrease confidence |

---

## Project Structure

```
Indian traffic sign detection/
├── requirements.txt          # Python dependencies
├── data.yaml                # Dataset config (37 classes)
├── setup.py                 # Environment setup
├── dataset_prep.py          # Dataset download
├── train.py                 # Training script
├── detect_live.py           # Webcam detection
├── detect_video.py          # Video detection
├── collect_images.py        # Image collection
├── auto_annotate.py        # Semi-auto annotation
├── evaluate.py             # Model evaluation
├── export_model.py         # Model export
├── dataset/                # Dataset (after setup)
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── custom_data/            # Custom collected data
│   ├── images/
│   └── labels/
├── runs/detect/            # Training outputs
│   └── indian_signs/
│       └── weights/
│           ├── best.pt
│           └── last.pt
└── evaluation_results/       # Evaluation outputs
```

---

## Hardware Recommendations

| Hardware | Model | Epoch Time | Detection FPS |
|----------|-------|-----------|---------------|
| NVIDIA RTX 3080+ | m | ~3 min | 60+ FPS |
| NVIDIA GTX 1080 | s | ~8 min | 30+ FPS |
| NVIDIA Laptop | n | ~15 min | 20+ FPS |
| CPU only | n | ~60 min | 5-10 FPS |
| Apple M1/M2 | n | ~10 min | 20+ FPS |

**Recommendation**: Start with `--model n` (nano) for fastest iteration, upgrade to `--model s` or `--model m` for better accuracy.

---

## Dataset Sources

1. **Roboflow Universe** (Recommended - FREE): https://universe.roboflow.com
   - Search: "indian traffic sign detection yolov8"
   - Download format: YOLOv8

2. **Manual collection**: Use `collect_images.py` to capture your own data

3. **Semi-automatic annotation**: Use `auto_annotate.py` with SAM2 + Grounding DINO (requires additional model downloads)

---

## Tips for Best Results

1. **More data = better model**: Aim for 2000+ labeled images
2. **Diverse conditions**: Capture in different lighting, weather, angles
3. **Data augmentation**: Enabled by default in training (rotation, scale, etc.)
4. **Class balance**: Ensure all 37 classes have reasonable representation
5. **Validation**: Check `runs/detect/indian_signs/results.csv` for mAP trends
6. **Early stopping**: Patience=20 by default - training auto-stops if no improvement

---

## Troubleshooting

**No GPU detected**: Install CUDA-enabled PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu118`

**Camera not working**: Try `--camera 1` or `--camera 2` for external cameras

**Out of memory**: Lower `--batch` size or `--imgsz` (e.g., `--batch 4 --imgsz 416`)

**Dataset download fails**: Manually download from Roboflow and place .zip in project folder, then run `python dataset_prep.py`
=======
# Indian_traffic_signs_detection
This project focuses on detecting and classifying Indian traffic signs using deep learning and computer vision techniques. The system is designed to enhance road safety and support intelligent transportation systems by automatically identifying traffic signs from images or real-time video streams.
>>>>>>> 2f9aae7e172990a319a3f12a88e2ed59f4d4a94a
