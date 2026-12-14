"""Prepare a YOLO-format dataset from raw images and .txt annotations.

Usage:
    # Organize your own annotated images from dataset/raw into train/val:
    python prepare_dataset.py --class-name coffee_mug

    # Or generate 20 varied sample images + YOLO annotations and split them:
    python prepare_dataset.py --generate-sample --class-name target_object
"""

import argparse
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_DIR = Path(__file__).resolve().parent


def generate_sample_dataset(raw_dir: Path, num_images: int = 20, seed: int = 42) -> None:
    """Create sample images of a distinct target object across varied angles, distances, and backgrounds."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480

    for idx in range(num_images):
        # Create varied backgrounds (gradients, textures, and distractor shapes)
        bg_type = idx % 4
        if bg_type == 0:
            # Smooth two-tone gradient
            c1 = np_rng.integers(30, 180, size=3, dtype=np.uint8)
            c2 = np_rng.integers(60, 220, size=3, dtype=np.uint8)
            alpha = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
            bg = ((1.0 - alpha) * c1 + alpha * c2).astype(np.uint8)
            bg = np.repeat(bg, height, axis=0)
        elif bg_type == 1:
            # Noisy textured surface
            base = np_rng.integers(50, 190, size=3, dtype=np.uint8)
            noise = np_rng.integers(-25, 26, size=(height, width, 3))
            bg = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif bg_type == 2:
            # Tiled / grid background
            base_val = int(np_rng.integers(140, 230))
            bg = np.full((height, width, 3), base_val, dtype=np.uint8)
            step = rng.choice([40, 60, 80])
            line_col = (base_val - 40, base_val - 35, base_val - 30)
            for x in range(0, width, step):
                cv2.line(bg, (x, 0), (x, height), line_col, 2)
            for y in range(0, height, step):
                cv2.line(bg, (0, y), (width, y), line_col, 2)
        else:
            # Vertical gradient with soft clutter shapes
            c1 = np_rng.integers(25, 130, size=3, dtype=np.uint8)
            c2 = np_rng.integers(90, 200, size=3, dtype=np.uint8)
            alpha = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
            bg = ((1.0 - alpha) * c1 + alpha * c2).astype(np.uint8)
            bg = np.repeat(bg, width, axis=1)

        # Add subtle background distractor shapes (non-target colors)
        for _ in range(rng.randint(2, 5)):
            dx = rng.randint(40, width - 40)
            dy = rng.randint(40, height - 40)
            r = rng.randint(15, 45)
            col = (rng.randint(60, 170), rng.randint(70, 180), rng.randint(40, 130))
            cv2.circle(bg, (dx, dy), r, col, -1)

        # Vary object distance (size), position, and rotation angle
        obj_w = rng.randint(70, 220)
        obj_h = int(obj_w * rng.uniform(0.75, 1.15))
        angle_deg = rng.uniform(-35.0, 35.0)

        margin_x = max(obj_w, obj_h) // 2 + 30
        margin_y = max(obj_w, obj_h) // 2 + 30
        cx = rng.randint(margin_x, width - margin_x)
        cy = rng.randint(margin_y, height - margin_y)

        # Render the target object on an isolated canvas to compute an exact rotated bounding box
        obj_canvas = np.zeros((height, width, 3), dtype=np.uint8)
        obj_mask = np.zeros((height, width), dtype=np.uint8)

        # Build an upright object patch first, then warp/rotate into place
        patch_size = max(obj_w, obj_h) * 2
        patch = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
        patch_mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
        pc = patch_size // 2

        x1, y1 = pc - obj_w // 2, pc - obj_h // 2
        x2, y2 = pc + obj_w // 2, pc + obj_h // 2

        # Distinct target object: bright orange-red body with dark border and white inner ring
        body_color = (25, 95, 240)  # BGR
        cv2.rectangle(patch, (x1, y1), (x2, y2), body_color, -1)
        cv2.rectangle(patch, (x1, y1), (x2, y2), (20, 20, 40), max(2, obj_w // 28))
        cv2.rectangle(patch_mask, (x1, y1), (x2, y2), 255, -1)

        inner_r = max(8, min(obj_w, obj_h) // 4)
        cv2.circle(patch, (pc, pc), inner_r, (245, 245, 245), -1)
        cv2.circle(patch, (pc, pc), max(4, inner_r // 2), (220, 120, 20), -1)

        rot_mat = cv2.getRotationMatrix2D((pc, pc), angle_deg, 1.0)
        rot_mat[0, 2] += cx - pc
        rot_mat[1, 2] += cy - pc

        cv2.warpAffine(patch, rot_mat, (width, height), dst=obj_canvas, flags=cv2.INTER_LINEAR)
        cv2.warpAffine(patch_mask, rot_mat, (width, height), dst=obj_mask, flags=cv2.INTER_NEAREST)

        # Slight lighting variation on the target object
        brightness = rng.uniform(0.85, 1.15)
        obj_canvas = np.clip(obj_canvas.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

        fg_pixels = obj_mask > 0
        image = bg.copy()
        image[fg_pixels] = obj_canvas[fg_pixels]

        # Compute tight axis-aligned bounding box from the rotated mask
        ys, xs = np.where(fg_pixels)
        bx1, bx2 = int(xs.min()), int(xs.max())
        by1, by2 = int(ys.min()), int(ys.max())

        norm_cx = ((bx1 + bx2) / 2.0) / width
        norm_cy = ((by1 + by2) / 2.0) / height
        norm_w = (bx2 - bx1 + 1) / float(width)
        norm_h = (by2 - by1 + 1) / float(height)

        stem = f"sample_{idx + 1:02d}"
        img_path = raw_dir / f"{stem}.jpg"
        lbl_path = raw_dir / f"{stem}.txt"

        cv2.imwrite(str(img_path), image)
        lbl_path.write_text(
            f"0 {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n",
            encoding="utf-8",
        )


def collect_annotated_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    """Find all image files in raw_dir that have a matching .txt YOLO label file."""
    pairs: list[tuple[Path, Path]] = []
    missing_labels: list[Path] = []

    for path in sorted(raw_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            label_path = path.with_suffix(".txt")
            if label_path.exists():
                pairs.append((path, label_path))
            else:
                missing_labels.append(path)

    if missing_labels:
        print(f"Warning: Skipped {len(missing_labels)} image(s) without matching .txt labels:")
        for img in missing_labels:
            print(f"  - {img.name}")

    return pairs


def reset_split_dirs(dataset_dir: Path) -> None:
    """Create clean train/val image and label directories."""
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        target = dataset_dir / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)


def split_and_copy(
    pairs: list[tuple[Path, Path]],
    dataset_dir: Path,
    val_split: float,
    seed: int,
) -> tuple[int, int]:
    """Split annotated pairs into train and val directories and return counts."""
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    if total == 1:
        print("Warning: Only 1 image found; copying it to both train and val.")
        train_pairs = shuffled
        val_pairs = shuffled
    else:
        val_count = max(1, min(total - 1, math.floor(total * val_split + 0.5)))
        val_pairs = shuffled[:val_count]
        train_pairs = shuffled[val_count:]

    for split_name, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        for img_path, lbl_path in split_pairs:
            shutil.copy2(img_path, dataset_dir / "images" / split_name / img_path.name)
            shutil.copy2(lbl_path, dataset_dir / "labels" / split_name / lbl_path.name)

    return len(train_pairs), len(val_pairs)


def write_data_yaml(dataset_dir: Path, class_name: str) -> Path:
    """Write Ultralytics data.yaml configuration file."""
    data_config = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: class_name},
    }
    yaml_path = dataset_dir / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_config, f, sort_keys=False)
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split annotated YOLO images from raw/ into train and val folders and write data.yaml."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_DIR / "dataset" / "raw",
        help="Directory containing raw images and matching .txt YOLO label files.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_DIR / "dataset",
        help="Output dataset directory for train/val folders and data.yaml.",
    )
    parser.add_argument(
        "--class-name",
        type=str,
        default="target_object",
        help="Single target class name (default: target_object).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of images placed in validation split (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible train/val splitting.",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate 20 varied sample images and YOLO labels in --raw-dir before splitting.",
    )
    args = parser.parse_args()

    if args.generate_sample:
        generate_sample_dataset(args.raw_dir, num_images=20, seed=args.seed)
        print(f"Generated 20 sample images and YOLO .txt annotations in {args.raw_dir}")

    if not args.raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {args.raw_dir}\n"
            "Place your images and .txt YOLO labels there, or run with --generate-sample."
        )

    pairs = collect_annotated_pairs(args.raw_dir)
    if not pairs:
        raise RuntimeError(
            f"No annotated image/label pairs found in {args.raw_dir}.\n"
            "Ensure each image has a matching .txt file in YOLO format, or run with --generate-sample."
        )

    reset_split_dirs(args.dataset_dir)
    train_count, val_count = split_and_copy(pairs, args.dataset_dir, args.val_split, args.seed)
    yaml_path = write_data_yaml(args.dataset_dir, args.class_name)

    print(f"Dataset prepared successfully at: {args.dataset_dir}")
    print(f"  Class name : {args.class_name} (id: 0)")
    print(f"  Train pairs: {train_count}")
    print(f"  Val pairs  : {val_count}")
    print(f"  Config file: {yaml_path}")


if __name__ == "__main__":
    main()
