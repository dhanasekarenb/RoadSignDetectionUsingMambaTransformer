"""Evaluate mamba_transformer_best.pth on the official GTSRB test set (12,630 images).

torchvision downloads the test images the first time:
    python evaluate.py --data ./gtsrb_data
"""
import argparse

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torchvision import datasets, transforms

from mamba_model import MambaTransformerClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="./gtsrb_data", help="where to download/read GTSRB")
parser.add_argument("--weights", default="mamba_transformer_best.pth")
args = parser.parse_args()

# Same preprocessing as dataset_loader.py
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
test_set = datasets.GTSRB(args.data, split="test", transform=transform, download=True)
loader = torch.utils.data.DataLoader(test_set, batch_size=256, num_workers=4)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MambaTransformerClassifier(num_classes=43).to(device)
model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True), strict=True)
model.eval()

preds, targets = [], []
with torch.no_grad():
    for images, labels in loader:
        preds.append(model(images.to(device)).argmax(1).cpu())
        targets.append(labels)
preds = torch.cat(preds).numpy()
targets = torch.cat(targets).numpy()

print(f"Test images: {len(targets)}")
print(f"Accuracy: {(preds == targets).mean() * 100:.2f}%")
print(f"Macro F1: {f1_score(targets, preds, average='macro'):.4f}")
cm = confusion_matrix(targets, preds, labels=range(43))
per_class = cm.diagonal() / cm.sum(axis=1)
for c in np.argsort(per_class)[:3]:
    print(f"Weak class {c}: {per_class[c] * 100:.1f}%")
