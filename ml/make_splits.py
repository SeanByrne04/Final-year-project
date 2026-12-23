# Decide once which image belongs to which split and save it as ml/splits/mvtec_splits.csv.
# The file is committed, so every model is trained and tested on exactly the same images.
import csv
import io
import random
from collections import Counter

from dataset import INDEX_PATH, mvtec_root
from preprocessing import CONFIG

COLUMNS = ["category", "split", "label", "defect_type", "image", "mask"]


def split_category(root, category):
    """Return the index rows of one category."""
    cfg = CONFIG["splits"]
    # A generator per category, so adding a category never changes the splits of the others.
    # Seeding with text is repeatable; Python's hash() of text changes on every run.
    rng = random.Random(f"{cfg['seed']}-{category}")

    def shuffled(folder):
        # Sort first: the order files come off the disk is not guaranteed
        files = sorted(folder.glob("*.png"), key=lambda p: p.name)
        if not files:
            raise FileNotFoundError(f"No .png images in {folder}")
        rng.shuffle(files)
        return files

    def row(split, image):
        defect_type = image.parent.name
        mask = ""
        if defect_type != "good":
            mask_path = root / category / "ground_truth" / defect_type / f"{image.stem}_mask.png"
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing mask {mask_path}")
            mask = mask_path.relative_to(root).as_posix()
        # Paths are relative to mvtec_root, so the index works on any PC
        return {"category": category, "split": split, "label": int(defect_type != "good"),
                "defect_type": defect_type, "image": image.relative_to(root).as_posix(), "mask": mask}

    good = shuffled(root / category / "train" / "good")
    n = round(len(good) * cfg["train_val_fraction"])
    rows = [row("train_val", p) for p in good[:n]] + [row("train", p) for p in good[n:]]

    # Split each defect type on its own, so val and test get the same mix of types
    for folder in sorted((p for p in (root / category / "test").iterdir() if p.is_dir()), key=lambda p: p.name):
        images = shuffled(folder)
        n = int(len(images) * cfg["val_fraction"])  # rounds down: an odd image goes to held-out test
        rows += [row("val", p) for p in images[:n]] + [row("test", p) for p in images[n:]]
    return sorted(rows, key=lambda r: (r["split"], r["image"]))


def build_index(root):
    """Return the whole index as CSV text."""
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    for category in sorted(CONFIG["categories"]):
        writer.writerows(split_category(root, category))
    return out.getvalue()


if __name__ == "__main__":
    text = build_index(mvtec_root())
    INDEX_PATH.parent.mkdir(exist_ok=True)
    INDEX_PATH.write_text(text, encoding="utf-8", newline="\n")
    counts = Counter((r["category"], r["split"], r["defect_type"]) for r in csv.DictReader(io.StringIO(text)))
    for (category, split, defect_type), n in sorted(counts.items()):
        print(f"{category:10} {split:10} {defect_type:15} {n}")
    print("Saved", INDEX_PATH)
