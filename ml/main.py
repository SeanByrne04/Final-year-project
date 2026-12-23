# Proof of concept: load MVTec AD images and run them through an (untrained) PASS/FAIL classifier
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import yaml
from PIL import Image

paths = yaml.safe_load((Path(__file__).parent / "config" / "paths.yaml").read_text(encoding="utf-8"))
DATA_DIR = Path(paths["mvtec_root"]) / paths["category"] / "test"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Collect images: "good" = PASS (0), any defect folder = FAIL (1)
samples = [(p, 0 if p.parent.name == "good" else 1) for p in DATA_DIR.glob("*/*.png")]
print(f"Found {len(samples)} images in {DATA_DIR}")
random.seed(0)
batch = random.sample(samples, 8)

# Load + resize to 128x128 tensors
imgs = [np.asarray(Image.open(p).convert("RGB").resize((128, 128)), dtype=np.float32) / 255 for p, _ in batch]
x = torch.tensor(np.stack(imgs)).permute(0, 3, 1, 2).to(device)


model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(32, 2),
).to(device)

with torch.no_grad():
    preds = model(x).argmax(dim=1).cpu().tolist()  # untrained -> predictions are random

# Show results
names = ["PASS", "FAIL"]
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for ax, img, (path, label), pred in zip(axes.flat, imgs, batch, preds):
    ax.imshow(img)
    ax.set_title(f"true: {names[label]}\npred: {names[pred]}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("ml/poc_results.png")
plt.show()