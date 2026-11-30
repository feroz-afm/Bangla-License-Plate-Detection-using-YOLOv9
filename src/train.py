"""Train YOLOv9-C on the prepared Bangla license plate dataset (Ultralytics).

Default settings match the Kaggle run reported in the README:
    yolo train model=yolov9c.yaml data=data.yaml epochs=50 imgsz=640

Usage:
    python src/train.py --data configs/data.yaml
    python src/train.py --data configs/data.yaml --model yolov9c.pt   # start from COCO weights
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--model", default="yolov9c.yaml",
                    help="yolov9c.yaml = train from scratch (as in the paper run); yolov9c.pt = fine-tune")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU, cpu for CPU")
    ap.add_argument("--name", default="yolov9c_bangla_lp")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, name=args.name, seed=0, plots=True)
    # Evaluate the best checkpoint on the held-out test split as well
    model.val(data=args.data, split="test", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
