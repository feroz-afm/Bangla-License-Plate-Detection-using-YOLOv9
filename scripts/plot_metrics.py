"""Generate summary graphs for the README from results/metrics_per_epoch.csv.

Usage:
    python scripts/plot_metrics.py

Outputs:
    assets/graphs/epoch_metrics.png   validation metrics per epoch
    assets/graphs/epoch_losses.png    training losses per epoch
    assets/graphs/dataset_split.png   images and boxes per split
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "metrics_per_epoch.csv"
OUT = ROOT / "assets" / "graphs"

# Categorical colours, used in a fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": TEXT,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "legend.frameon": False,
})


def load():
    with open(CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def label_end(ax, x, y, text):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT, fontsize=10)


def epoch_metrics(d):
    ep = d["epoch"]
    best = max(range(len(ep)), key=lambda i: (d["mAP50_95"][i], d["mAP50"][i]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)

    ax = axes[0]
    for key, name, c in [("precision", "Precision", BLUE), ("recall", "Recall", ORANGE),
                         ("mAP50", "mAP@50", AQUA)]:
        ax.plot(ep, d[key], color=c, label=f"{name} (final {d[key][-1]:.3f})")
    ax.set_title("Precision, recall and mAP@50 (validation)", loc="left")
    ax.set_ylim(0.7, 1.0)
    ax.legend(loc="lower right")

    ax = axes[1]
    ax.plot(ep, d["mAP50_95"], color=BLUE, label="mAP@50-95")
    ax.scatter([ep[best]], [d["mAP50_95"][best]], s=64, color=BLUE, edgecolor="white",
               linewidth=2, zorder=3)
    ax.annotate(f"best epoch {int(ep[best])}: {d['mAP50_95'][best]:.3f}",
                (ep[best], d["mAP50_95"][best]), xytext=(-150, -36),
                textcoords="offset points", color=TEXT, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_title("mAP@50-95 (validation)", loc="left")
    ax.set_ylim(0.35, 0.7)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, 51)
    fig.tight_layout()
    fig.savefig(OUT / "epoch_metrics.png", dpi=150)
    plt.close(fig)


def epoch_losses(d):
    ep = d["epoch"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, name, c in [("train_box_loss", "Box loss", BLUE), ("train_cls_loss", "Class loss", ORANGE),
                         ("train_dfl_loss", "DFL loss", AQUA)]:
        ax.plot(ep, d[key], color=c, label=name)
        label_end(ax, ep, d[key], f"{d[key][-1]:.2f}")
    ax.set_title("Training losses per epoch", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xlim(0, 54)
    ax.set_ylim(0, None)
    ax.axvline(41, color=MUTED, linewidth=1, linestyle="--")
    ax.text(41.5, 2.6, "mosaic off\n(last 10 epochs)", color=MUTED, fontsize=9)
    ax.legend(loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "epoch_losses.png", dpi=150)
    plt.close(fig)


def dataset_split():
    # Images from the notebook split; boxes from the training log (train 17,069, val 4,841)
    splits = ["Train (70%)", "Validation (20%)", "Test (10%)"]
    images = [3214, 918, 460]
    boxes = [17069, 4841, 24174 - 17069 - 4841]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, vals, title in [(axes[0], images, "Images per split"), (axes[1], boxes, "Bounding boxes per split")]:
        bars = ax.barh(splits[::-1], vals[::-1], color=BLUE, height=0.55)
        for b, v in zip(bars, vals[::-1]):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {v:,}", va="center", color=TEXT)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, max(vals) * 1.2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_split.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    epoch_metrics(data)
    epoch_losses(data)
    dataset_split()
    print("Saved graphs to", OUT)
