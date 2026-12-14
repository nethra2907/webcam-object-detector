"""Train a custom YOLO object detector, report validation metrics, and export models.

Usage:
    python train.py
    python train.py --data dataset/data.yaml --epochs 50
"""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = PROJECT_DIR / "dataset" / "data.yaml"
DEFAULT_MODELS_DIR = PROJECT_DIR / "models"
DEFAULT_BASE_WEIGHTS = "yolo11n.pt"


def get_device() -> str | int:
    """Use the first CUDA GPU if available; otherwise fall back to CPU."""
    if torch.cuda.is_available():
        return 0
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a custom YOLO detector on a small dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to dataset data.yaml.")
    parser.add_argument("--weights", type=str, default=DEFAULT_BASE_WEIGHTS, help="Pretrained YOLO weights.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs (default: 50).")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15).")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size (default: 640).")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8).")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Output folder for saved models.")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset config not found at {args.data}. Run 'python prepare_dataset.py' first."
        )

    device = get_device()
    device_label = f"GPU ({torch.cuda.get_device_name(0)})" if device == 0 else "CPU"
    print(f"Training device: {device_label}")
    print(f"Base weights   : {args.weights}")
    print(f"Dataset config : {args.data}")

    model = YOLO(args.weights)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=0,
        project=str(PROJECT_DIR / "runs"),
        name="target_detector",
        exist_ok=True,
        # Augmentations tailored for a small (~20 image) dataset
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    trained_best = Path(results.save_dir) / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {trained_best}")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    saved_pt = args.models_dir / "best.pt"
    shutil.copy2(trained_best, saved_pt)
    print(f"\nSaved best PyTorch weights to: {saved_pt}")

    # Validate the saved best.pt weights and report metrics
    best_model = YOLO(str(saved_pt))
    val_results = best_model.val(data=str(args.data), imgsz=args.imgsz, device=device, workers=0)

    map50 = float(val_results.box.map50)
    precision = float(val_results.box.mp)
    recall = float(val_results.box.mr)

    print("\nValidation Metrics (best.pt):")
    print(f"  mAP50    : {map50:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")

    # Export an ONNX copy alongside models/best.pt
    exported_onnx = Path(best_model.export(format="onnx", imgsz=args.imgsz))
    saved_onnx = args.models_dir / "best.onnx"
    if exported_onnx.resolve() != saved_onnx.resolve():
        shutil.move(str(exported_onnx), str(saved_onnx))
    print(f"Exported ONNX model to: {saved_onnx}")


if __name__ == "__main__":
    main()
