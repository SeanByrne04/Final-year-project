# Tests of the split index and the Dataset. Those with the `root` argument need the MVTec AD files.
import csv
import hashlib
from collections import Counter

import pytest
import torch

import make_splits
from dataset import INDEX_PATH, DefectDataset, make_loader
from preprocessing import CONFIG, load_image, preprocess

SPLITS = ["train", "train_val", "val", "test"]
CATEGORIES = CONFIG["categories"]

# Images in the original MVTec AD folders: (train/good, {test type: count})
FOLDER_COUNTS = {
    "wood": (247, {"good": 19, "color": 8, "combined": 11, "hole": 10, "liquid": 10, "scratch": 21}),
    "bottle": (209, {"good": 20, "broken_large": 20, "broken_small": 22, "contamination": 21}),
}

with open(INDEX_PATH, newline="", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))


@pytest.mark.parametrize("category", FOLDER_COUNTS)
def test_split_counts(category):
    train_total, test_types = FOLDER_COUNTS[category]
    counts = Counter((r["split"], r["defect_type"]) for r in ROWS if r["category"] == category)
    expected = {("train_val", "good"): round(train_total * 0.1)}
    expected["train", "good"] = train_total - expected["train_val", "good"]
    for defect_type, n in test_types.items():
        expected["val", defect_type] = n // 2
        expected["test", defect_type] = n - n // 2
    assert counts == expected


def test_no_image_is_listed_twice():
    images = [r["image"] for r in ROWS]
    assert len(images) == len(set(images))


def test_labels_masks_and_folders_agree():
    for r in ROWS:
        category, part, folder, name = r["image"].split("/")  # also fails on absolute paths
        assert (category, folder) == (r["category"], r["defect_type"])
        assert part == ("train" if r["split"] in ("train", "train_val") else "test")
        assert r["label"] == ("0" if folder == "good" else "1")
        stem = name.removesuffix(".png")
        assert r["mask"] == ("" if folder == "good" else f"{category}/ground_truth/{folder}/{stem}_mask.png")


def test_training_images_are_all_good():
    assert {r["label"] for r in ROWS if r["split"] in ("train", "train_val")} == {"0"}


def test_index_can_be_reproduced(root):
    # read_text ignores the line endings git may change on Windows
    assert make_splits.build_index(root) == INDEX_PATH.read_text(encoding="utf-8")


def test_other_categories_do_not_change_a_split(root, monkeypatch):
    monkeypatch.setitem(CONFIG, "categories", ["wood"])
    wood_only = make_splits.build_index(root).splitlines()[1:]
    assert wood_only == [line for line in INDEX_PATH.read_text(encoding="utf-8").splitlines()
                         if line.startswith("wood,")]


def test_no_identical_image_in_two_splits(root):
    # The same picture under two file names would leak training data into the test
    seen = {}
    for r in ROWS:
        digest = hashlib.sha256((root / r["image"]).read_bytes()).hexdigest()
        other = seen.setdefault(digest, r)
        assert other["split"] == r["split"], f"{other['image']} and {r['image']} are the same picture"


def test_augmentation_refused_outside_train():
    for split in SPLITS[1:]:
        with pytest.raises(ValueError, match="train split only"):
            DefectDataset("wood", split, use_augmentation=True)


def test_unknown_category_raises():
    with pytest.raises(ValueError, match="No images"):
        DefectDataset("teapot", "val")


@pytest.mark.parametrize("category", CATEGORIES)
def test_val_items(root, category):
    dataset = DefectDataset(category, "val")
    for item, row in zip(dataset, dataset.rows):
        assert item["image"].shape == (3, 224, 224) and item["mask"].shape == (1, 224, 224)
        assert item["label"] == int(row["label"])
        assert set(item["mask"].unique().tolist()) <= {0, 1}
        if item["label"] == 0:
            assert item["mask"].sum() == 0
    # What training sees is exactly what the inspection node will get for the same image
    assert torch.equal(dataset[0]["image"], preprocess(load_image(root / dataset.rows[0]["image"])))


def test_repeatable_without_and_with_augmentation(root):
    plain = DefectDataset("wood", "train")
    assert torch.equal(plain[0]["image"], plain[0]["image"])
    augmented = DefectDataset("wood", "train", use_augmentation=True)
    torch.manual_seed(3)
    first, second = augmented[0]["image"], augmented[0]["image"]
    torch.manual_seed(3)
    assert torch.equal(augmented[0]["image"], first)
    assert not torch.equal(first, second)


def test_loader_batches(root):
    batch = next(iter(make_loader("bottle", "val", batch_size=4)))
    assert batch["image"].shape == (4, 3, 224, 224) and batch["mask"].shape == (4, 1, 224, 224)
    assert batch["label"].shape == (4,) and len(batch["path"]) == len(batch["defect_type"]) == 4


def test_only_train_is_shuffled_and_the_seed_fixes_the_order(root):
    def order(split, seed):
        return [int(i) for i in make_loader("wood", split, 1, seed=seed).sampler]

    assert order("val", 0) == list(range(38))
    assert order("train", 0) == order("train", 0) != order("train", 1)
    assert order("train", 0) != list(range(222))


def test_workers_augment_differently(root):
    # Two worker processes get the same picture; the same random change twice would be a seeding bug
    loader = make_loader("wood", "train", batch_size=1, use_augmentation=True, num_workers=2)
    loader.dataset.rows = [loader.dataset.rows[0]] * 2
    first, second = [batch["image"] for batch in loader]
    assert not torch.equal(first, second)
