"""
Dataset loading and preprocessing for AWA2.
Splits images into train/val sets with stratified sampling.
"""
import os
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

from config import (
    DATA_DIR, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS,
    VAL_SPLIT, RANDOM_SEED, NUM_CLASSES
)


class AWA2Dataset(Dataset):
    """AWA2 image classification dataset."""

    def __init__(self, root_dir: Path, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []  # (image_path, label_idx)
        self.classes = []
        self.class_to_idx = {}

        # Each subdirectory is a class
        class_dirs = sorted([
            d for d in root_dir.iterdir() if d.is_dir()
        ])
        self.classes = [d.name for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        for class_dir in class_dirs:
            label = self.class_to_idx[class_dir.name]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    self.samples.append((str(img_path), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transforms(train: bool = True) -> transforms.Compose:
    """Get image transforms. Consistent across all models for fair comparison."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def get_dataloaders() -> Tuple[DataLoader, DataLoader, list]:
    """Create train and validation dataloaders with stratified split."""
    # Load full dataset (no transforms yet — we apply them via subset wrappers)
    full_dataset = AWA2Dataset(DATA_DIR)

    # Stratified split
    labels = [s[1] for s in full_dataset.samples]
    train_idx, val_idx = train_test_split(
        range(len(full_dataset)),
        test_size=VAL_SPLIT,
        stratify=labels,
        random_state=RANDOM_SEED,
    )

    # Wrap subsets with different transforms
    train_dataset = TransformSubset(full_dataset, train_idx, get_transforms(train=True))
    val_dataset = TransformSubset(full_dataset, val_idx, get_transforms(train=False))

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=False,
    )

    print(f"Dataset: {len(full_dataset)} images, {NUM_CLASSES} classes")
    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    return train_loader, val_loader, full_dataset.classes


class TransformSubset(Dataset):
    """A subset of a dataset with its own transform."""

    def __init__(self, dataset: AWA2Dataset, indices: list, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img_path, label = self.dataset.samples[self.indices[idx]]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


if __name__ == "__main__":
    train_loader, val_loader, classes = get_dataloaders()
    print(f"\nClasses: {classes[:5]}... ({len(classes)} total)")
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}, Labels: {labels[:5]}")
