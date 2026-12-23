# Save before/after figures of the pre-processing to ml/figures/ for the report
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # only saves files, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from dataset import DefectDataset
from preprocessing import (CONFIG, augment, centre_crop, denormalise, load_image, load_mask, preprocess,
                           preprocess_mask, resize)

FIGURES = Path(__file__).parent / "figures"


def share_cut(mask):
    """Share of the defect's pixels that the centre crop removes."""
    resized = resize(mask)
    return 1 - centre_crop(resized).sum() / resized.sum()


def pick_examples(dataset):
    """A good part, the defect the crop cuts most, and the first image of two other defect types."""
    good = next(r for r in dataset.rows if r["label"] == "0")
    defects = [r for r in dataset.rows if r["label"] == "1"]
    most_cut = max(defects, key=lambda r: share_cut(load_mask(dataset.root / r["mask"])))
    others = {}
    for r in defects:
        if r["defect_type"] != most_cut["defect_type"]:
            others.setdefault(r["defect_type"], r)
    return [good, most_cut] + list(others.values())[:2]


def before_after(category):
    dataset = DefectDataset(category, "val")  # never the held-out test split
    rows = pick_examples(dataset)
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.5, 2.65 * len(rows) + 0.8), layout="constrained")
    for (before, after, overlay), row in zip(axes, rows):
        rgb = load_image(dataset.root / row["image"])
        h, w = rgb.shape[:2]
        result = denormalise(preprocess(rgb))

        before.imshow(rgb)
        side = min(h, w) * CONFIG["crop"] / CONFIG["resize"]  # crop size in original pixels
        before.add_patch(Rectangle(((w - side) / 2, (h - side) / 2), side, side, fill=False, ec="cyan", lw=1.5))
        before.set_title(f"Original {w} x {h}", fontsize=9)
        before.set_ylabel(row["defect_type"].replace("_", " "), fontsize=11)
        after.imshow(result)
        after.set_title(f"Processed {result.shape[1]} x {result.shape[0]}", fontsize=9)
        overlay.imshow(result)
        if row["mask"]:
            mask = load_mask(dataset.root / row["mask"])
            before.contour(mask, levels=[0.5], colors="red", linewidths=1.2)
            small = preprocess_mask(mask)[0].numpy()
            overlay.imshow(np.ma.masked_equal(small, 0), cmap="autumn", vmin=1, vmax=2, alpha=0.5,
                           interpolation="nearest")
            overlay.set_title(f"Mask ({share_cut(mask):.0%} of defect cropped off)", fontsize=9)
        else:
            overlay.set_title("Mask (no defect)", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Pre-processing: {category} (validation split)", fontsize=13)
    fig.legend(handles=[Line2D([], [], color="cyan", label="centre crop"),
                        Line2D([], [], color="red", label="defect outline / mask")],
               loc="outside lower center", ncols=2, fontsize=9, facecolor="lightgrey")
    save(fig, f"preprocessing_{category}.png")


def augmentation_examples(columns=5):
    torch.manual_seed(0)
    categories = CONFIG["categories"]
    fig, axes = plt.subplots(len(categories), columns, figsize=(10, 2.1 * len(categories) + 0.6),
                             layout="constrained", squeeze=False)
    for axis_row, category in zip(axes, categories):
        dataset = DefectDataset(category, "train")
        rgb = load_image(dataset.root / dataset.rows[0]["image"])
        for i, ax in enumerate(axis_row):
            ax.imshow(denormalise(preprocess(augment(rgb) if i else rgb)))
            ax.set_title(f"{category}: augmented {i}" if i else f"{category}: no augmentation", fontsize=9)
            ax.axis("off")
    fig.suptitle("Random augmentation of one good training image per category", fontsize=13)
    save(fig, "augmentation.png")


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)
    print("Saved", FIGURES / name)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    for name in CONFIG["categories"]:
        before_after(name)
    augmentation_examples()
