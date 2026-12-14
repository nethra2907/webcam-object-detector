# Real-Time Custom Object Detector

A runnable Python application that trains a custom Ultralytics YOLO detector on a small single-class dataset (~20 images) and detects that target object in real time from a webcam using OpenCV.

## Project Structure

```text
webcam-object-detector/
├── dataset/
│   ├── raw/                  # Place your images + matching .txt YOLO labels here
│   ├── images/
│   │   ├── train/            # Training images (auto-populated by prepare_dataset.py)
│   │   └── val/              # Validation images (auto-populated by prepare_dataset.py)
│   ├── labels/
│   │   ├── train/            # Training YOLO .txt labels
│   │   └── val/              # Validation YOLO .txt labels
│   └── data.yaml             # Ultralytics dataset config (auto-generated)
├── models/
│   ├── best.pt               # Best trained PyTorch weights
│   └── best.onnx             # Exported ONNX model
├── prepare_dataset.py        # Splits raw images + labels into train/val and writes data.yaml
├── train.py                  # Trains YOLO, prints mAP50/precision/recall, exports best.pt & best.onnx
├── detect.py                 # Real-time webcam detection (press 'q' to quit)
├── requirements.txt
└── README.md
```

## Setup

Create and activate a virtual environment, then install dependencies:

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Prepare Your Dataset

### Option A: Use your own ~20 images
1. Capture roughly 20 images of your target object from varied angles, distances, and backgrounds.
2. Annotate each image in YOLO format (one `.txt` file per image alongside the image, with class ID `0`, e.g., `0 0.512000 0.483000 0.240000 0.310000`).
3. Put the images and `.txt` files inside `dataset/raw/` (replacing the sample files).
4. Run `prepare_dataset.py` with your object's class name:
   ```bash
   python prepare_dataset.py --class-name coffee_mug
   ```

### Option B: Generate the included 20-image sample dataset
```bash
python prepare_dataset.py --generate-sample --class-name target_object
```

Whenever you add more annotated images to `dataset/raw/`, re-run `python prepare_dataset.py --class-name <your_class>` to refresh `train/`, `val/`, and `data.yaml`.

## 2. Train the Model

```bash
python train.py
```

- Automatically uses a CUDA GPU if available, otherwise falls back to CPU.
- Trains a pretrained `yolo11n.pt` model with small-dataset augmentations and early stopping (`patience=15`).
- Prints validation `mAP50`, `Precision`, and `Recall`.
- Saves `models/best.pt` and exports `models/best.onnx`.

## 3. Run Real-Time Webcam Detection

```bash
python detect.py
```

Optional flags:
- `--camera <index>`: choose a different webcam index (defaults to `0`).
- `--weights <path>`: specify a custom `.pt` weights file (defaults to `models/best.pt`).

Tuning confidence:
- Edit `CONFIDENCE_THRESHOLD` at the top of `detect.py` (defaults to `0.5`).

Press `q` in the video window to quit cleanly.
