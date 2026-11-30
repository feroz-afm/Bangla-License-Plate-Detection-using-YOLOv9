"""Prepare the Bangla LPDB-A dataset for YOLOv9 training.

This script reproduces the data pipeline from the Kaggle notebook:
  1. merge the two LPDB-A parts into one folder (file names get a part prefix),
  2. split the images 70 / 20 / 10 into train / val / test,
  3. rewrite every label to class 0 (`license_plate`) and drop invalid boxes.

Unlike the notebook, the split uses a fixed random seed so it can be reproduced.

Usage:
    python src/prepare_dataset.py --src "/kaggle/input/bangla-lpdb-a/Bangla LPDB - A" --out data/LPDB_split
    python src/prepare_dataset.py --src "..." --out data/LPDB_plates --plates-only
"""
import argparse
import random
import shutil
from pathlib import Path

PART1 = "Bangladeshi_Vehicle_Image_with_visible_license_plate"  # full vehicle images, 1 class
PART2 = "Bangla_License_Plate"  # cropped plates, 102 word/letter/digit classes
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".jfif"}
SPLITS = {"train": 0.7, "val": 0.2, "test": 0.1}


def collect_pairs(src: Path, parts):
    """Return (image, label, new_stem) for every image that has a label file."""
    pairs = []
    for part in parts:
        folder = src / part
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl = img.with_suffix(".txt")
            if lbl.exists():
                pairs.append((img, lbl, f"{part}_{img.stem}"))
    return pairs


def relabel(text: str):
    """Force class 0 and keep only valid normalised YOLO boxes."""
    kept, dropped = [], 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cx, cy, w, h = map(float, parts[1:5])
        except ValueError:
            dropped += 1
            continue
        if 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1:
            kept.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        else:
            dropped += 1
    return kept, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder that contains the two LPDB-A parts")
    ap.add_argument("--out", default="data/LPDB_split", help="output dataset folder")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plates-only", action="store_true",
                    help="use only part 1 (whole-plate boxes) for pure plate localisation")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    parts = [PART1] if args.plates_only else [PART1, PART2]
    pairs = collect_pairs(src, parts)
    random.Random(args.seed).shuffle(pairs)

    n = len(pairs)
    n_train, n_val = int(n * SPLITS["train"]), int(n * SPLITS["val"])
    chunks = {"train": pairs[:n_train], "val": pairs[n_train:n_train + n_val], "test": pairs[n_train + n_val:]}

    total_kept = total_dropped = 0
    for split, items in chunks.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        boxes = 0
        for img, lbl, stem in items:
            shutil.copy(img, out / "images" / split / f"{stem}{img.suffix}")
            kept, dropped = relabel(lbl.read_text(encoding="utf-8", errors="ignore"))
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(kept))
            boxes += len(kept)
            total_kept += len(kept)
            total_dropped += dropped
        print(f"{split:5s}: {len(items):5d} images, {boxes:6d} boxes")
    print(f"total: {n} images, {total_kept} boxes kept, {total_dropped} dropped")


if __name__ == "__main__":
    main()
