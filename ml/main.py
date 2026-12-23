# Proof of concept: run pre-processed MVTec AD images through an (untrained) PASS/FAIL classifier
from pathlib import Path
import random
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import yaml

from dataset import PATHS_FILE, DefectDataset
from preprocessing import denormalise

category = yaml.safe_load(PATHS_FILE.read_text(encoding="utf-8"))["category"]
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
random.seed(0)
torch.manual_seed(0)  # fixes the random weights of the untrained model

# Labels: "good" = PASS (0), any defect = FAIL (1). Uses val, so the held-out test stays unseen
dataset = DefectDataset(category, "val")
print(f"Found {len(dataset)} {category} validation images")
batch = [dataset[i] for i in random.sample(range(len(dataset)), 8)]
x = torch.stack([item["image"] for item in batch]).to(device)  # (8, 3, 224, 224)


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
for ax, item, pred in zip(axes.flat, batch, preds):
    ax.imshow(denormalise(item["image"]))
    ax.set_title(f"true: {names[item['label']]}\npred: {names[pred]}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "poc_results.png")
plt.show()
