"""Real-time multiple object detection using YOLO11."""

import argparse
import sys
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent

# Use pretrained YOLO11 model for multiple common objects
DEFAULT_WEIGHTS = PROJECT_DIR / "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.40
DEFAULT_CAMERA_INDEX = 0


def get_device():
    return 0 if torch.cuda.is_available() else "cpu"


def detect_and_annotate(frame, model, device):

    results = model.predict(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        device=device,
        verbose=False
    )

    annotated = frame.copy()
    detections = []

    boxes = results[0].boxes

    if boxes is not None:
        for box in boxes:

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            # Get actual object name from model
            if isinstance(model.names, dict):
                object_name = model.names[class_id]
            else:
                object_name = model.names[class_id]

            label = f"{object_name}: {confidence * 100:.1f}%"

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            detections.append(label)

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )

            text_y = max(y1 - 10, text_h + 10)

            cv2.rectangle(
                annotated,
                (x1, text_y - text_h - 5),
                (x1 + text_w + 8, text_y + baseline),
                (0, 255, 0),
                -1
            )

            # Display object name and confidence
            cv2.putText(
                annotated,
                label,
                (x1 + 4, text_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA
            )

    return annotated, detections


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX
    )

    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS
    )

    args = parser.parse_args()

    if not args.weights.exists():
        print(f"Model not found: {args.weights}")
        sys.exit(1)

    device = get_device()

    print("Loading YOLO model...")

    model = YOLO(str(args.weights))

    print("Available object classes:")
    print(model.names)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Cannot open webcam.")
        sys.exit(1)

    print("\nMultiple Object Detection Started!")
    print("Press Q to exit.")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Cannot read webcam frame.")
                break

            annotated_frame, detections = detect_and_annotate(
                frame,
                model,
                device
            )

            # Show number of detected objects
            count = len(detections)

            cv2.putText(
                annotated_frame,
                f"Objects Detected: {count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "YOLO11 Multiple Object Detection",
                annotated_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
