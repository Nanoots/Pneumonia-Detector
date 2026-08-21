"""Dataset + transforms shared by training, evaluation and the web app."""
import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
# ImageNet statistics: the backbone was pretrained with them, so we keep them
# even though X-rays are greyscale (the single channel is replicated to 3).
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CLASSES = ["NORMAL", "PNEUMONIA"]  # index 1 == positive class


def train_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        # Chest films are roughly upright and centred, so keep geometry gentle:
        # aggressive rotation/shear invents anatomy that never occurs in practice.
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.08)),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_split(csv_path: str, split: str):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


class XrayDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["path"]).convert("L")
        y = float(CLASSES.index(r["label"]))
        return self.transform(img), torch.tensor(y)


def prepare_pil(img: Image.Image) -> torch.Tensor:
    """Single PIL image -> 1x3x224x224 batch, for inference in the app."""
    return eval_transform()(img.convert("L")).unsqueeze(0)
