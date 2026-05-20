"""
detect_image.py — Detect faces in a still image file.
Usage: python detect_image.py --image photo.jpg
"""

import cv2
import argparse
import numpy as np
from pathlib import Path
from face_detection import HaarDetector, draw_detections, CONFIG


def detect_image(image_path: str, output_path: str = None, show: bool = True):
    path = Path(image_path)
    if not path.exists():
        print(f"❌ File not found: {image_path}")
        return

    frame = cv2.imread(str(path))
    if frame is None:
        print(f"❌ Could not read image: {image_path}")
        return

    print(f"📷 Image: {path.name}  ({frame.shape[1]}x{frame.shape[0]})")

    detector   = HaarDetector(CONFIG)
    detections = detector.detect(frame)
    frame      = draw_detections(frame, detections, False, False)

    print(f"✅ Detected {len(detections)} face(s)")

    # Save annotated image
    out = output_path or str(path.stem) + "_detected" + path.suffix
    cv2.imwrite(out, frame)
    print(f"💾 Saved: {out}")

    if show:
        cv2.imshow("Face Detection Result  (press any key to close)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect faces in a still image")
    parser.add_argument("--image",  required=True, help="Path to input image")
    parser.add_argument("--output", default=None,  help="Path to save annotated image")
    parser.add_argument("--no-show", action="store_true", help="Don't display the result window")
    args = parser.parse_args()

    detect_image(args.image, args.output, show=not args.no_show)
