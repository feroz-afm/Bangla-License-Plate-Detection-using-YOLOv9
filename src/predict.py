"""Detect Bangla license plates in images and optionally read them with Tesseract OCR.

Usage:
    python src/predict.py --weights weights/best.pt --source path/to/image_or_folder
    python src/predict.py --weights weights/best.pt --source car.jpg --ocr

The default confidence (0.45) is the F1-optimal threshold from the validation F1 curve.
OCR needs `tesseract-ocr` and the Bengali language pack (`tesseract-ocr-ben`).
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def read_plate(crop):
    import pytesseract  # optional dependency

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return pytesseract.image_to_string(gray, lang="ben+eng").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--ocr", action="store_true", help="run Tesseract (ben+eng) on each detected plate")
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.predict(args.source, conf=args.conf, imgsz=args.imgsz, save=True,
                            project=args.out, name="predict", exist_ok=True)

    crops_dir = Path(args.out) / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        name = Path(r.path).stem
        for i, (box, conf) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())):
            x1, y1, x2, y2 = map(int, box)
            crop = r.orig_img[y1:y2, x1:x2]
            cv2.imwrite(str(crops_dir / f"{name}_{i}.jpg"), crop)
            line = f"{name}: plate {i} conf={conf:.2f} box=({x1},{y1},{x2},{y2})"
            if args.ocr:
                line += f" text={read_plate(crop)!r}"
            print(line)
    print(f"Annotated images saved to {Path(args.out) / 'predict'}, crops to {crops_dir}")


if __name__ == "__main__":
    main()
