# PyTorch Dataset that reads the committed split index (ml/splits/mvtec_splits.csv)
import csv
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from preprocessing import CONFIG, augment, load_image, load_mask, preprocess, preprocess_mask

INDEX_PATH = Path(__file__).parent / "splits" / "mvtec_splits.csv"
PATHS_FILE = Path(__file__).parent / "config" / "paths.yaml"  # personal to each PC, not committed


def mvtec_root():
    return Path(yaml.safe_load(PATHS_FILE.read_text(encoding="utf-8"))["mvtec_root"])


class DefectDataset(Dataset):
    """One category and one split: train, train_val, val or test."""

    def __init__(self, category, split, use_augmentation=False):
        if use_augmentation and split != "train":
            raise ValueError(f"Augmentation is for the train split only, not {split!r}")
        with open(INDEX_PATH, newline="", encoding="utf-8") as f:
            self.rows = [r for r in csv.DictReader(f) if r["category"] == category and r["split"] == split]
        if not self.rows:
            raise ValueError(f"No images for category {category!r}, split {split!r} in {INDEX_PATH.name}")
        self.root = mvtec_root()
        self.use_augmentation = use_augmentation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        rgb = load_image(self.root / row["image"])
        if self.use_augmentation:
            rgb = augment(rgb)  # the mask needs no matching change: train images are all good
        if row["mask"]:
            mask = preprocess_mask(load_mask(self.root / row["mask"]))
        else:
            mask = torch.zeros(1, CONFIG["crop"], CONFIG["crop"], dtype=torch.uint8)
        return {
            "image": preprocess(rgb),
            "mask": mask,
            # From the folder name, not the mask: the crop could remove a defect at the edge
            "label": int(row["label"]),
            "defect_type": row["defect_type"],
            "path": row["image"],
        }


def make_loader(category, split, batch_size, use_augmentation=False, num_workers=0, seed=0):
    """Batches of one split. Only train is shuffled, in an order fixed by the seed.

    With num_workers=0, augmentation uses torch's global generator, so a training script
    must also call torch.manual_seed() once at the start to be repeatable.
    """
    return DataLoader(
        DefectDataset(category, split, use_augmentation),
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
