# dataset.py — Dataset loader, augmentation, and class-weight computation

import os
import random
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

import config


# ─── Transforms ───────────────────────────────────────────────────────────────

def get_transforms(split: str = "train"):
    """
    Return torchvision transform pipeline.

    split : "train" | "val" | "test"

    Training augmentations are tailored for dental radiograph / intraoral
    photo characteristics:
      • mild rotation & flipping  (teeth can appear at any angle)
      • slight brightness/contrast jitter  (variable X-ray exposure)
      • random affine  (small positional variance)
      • Gaussian blur  (simulate slight focus loss)
      • normalise to ImageNet-like statistics — reasonable even without
        pretraining because it keeps activations in a healthy range.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE + 20, config.IMG_SIZE + 20)),
            transforms.RandomCrop(config.IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.9, 1.1),
            ),
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.1,
            ),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.08)),   # occlusion
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─── Dataset ──────────────────────────────────────────────────────────────────

class CariesDataset(Dataset):
    """
    Folder-based binary dataset:

        root/
          healthy/   *.jpg  *.png  …
          caries/    *.jpg  *.png  …

    Labels:  healthy → 0,  caries → 1
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        return_path: bool = False,
    ):
        self.root        = Path(root)
        self.split       = split
        self.transform   = transform or get_transforms(split)
        self.return_path = return_path
        self.class_names = config.CLASS_NAMES

        self.samples: list[Tuple[Path, int]] = []
        self._load_samples()

    def _load_samples(self):
        for label, cls in enumerate(self.class_names):
            cls_dir = self.root / cls
            if not cls_dir.exists():
                raise FileNotFoundError(
                    f"Class directory not found: {cls_dir}\n"
                    f"Expected structure: {self.root}/<class_name>/<images>"
                )
            for fp in cls_dir.iterdir():
                if fp.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((fp, label))

        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

        # deterministic shuffle for reproducibility
        rng = random.Random(config.SEED)
        rng.shuffle(self.samples)

    # ── class counts & weights ────────────────────────────────────────────────

    def class_counts(self) -> dict:
        counts = {cls: 0 for cls in self.class_names}
        for _, lbl in self.samples:
            counts[self.class_names[lbl]] += 1
        return counts

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for CrossEntropyLoss."""
        counts = self.class_counts()
        total  = len(self.samples)
        weights = torch.tensor(
            [total / (len(self.class_names) * counts[c])
             for c in self.class_names],
            dtype=torch.float32,
        )
        return weights

    def sampler_weights(self) -> list[float]:
        """Per-sample weights for WeightedRandomSampler."""
        class_w = self.class_weights()
        return [float(class_w[lbl]) for _, lbl in self.samples]

    # ── Dataset protocol ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        fp, label = self.samples[idx]
        image = Image.open(fp).convert("RGB")
        if self.transform:
            image = self.transform(image)
        if self.return_path:
            return image, label, str(fp)
        return image, label


# ─── DataLoader factory ───────────────────────────────────────────────────────

def build_loaders(
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Build train / val / test DataLoaders.

    Returns (train_loader, val_loader, test_loader, class_weights)
    """
    train_ds = CariesDataset(config.TRAIN_DIR, split="train")
    val_ds   = CariesDataset(config.VAL_DIR,   split="val")
    test_ds  = CariesDataset(config.TEST_DIR,  split="test",
                              return_path=True)

    # ── optional weighted sampler for class imbalance ──
    if use_weighted_sampler:
        w       = train_ds.sampler_weights()
        sampler = WeightedRandomSampler(
            weights=w, num_samples=len(w), replacement=True
        )
        train_loader = DataLoader(
            train_ds, batch_size=config.BATCH_SIZE,
            sampler=sampler,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
            num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
        )

    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY,
    )

    counts = train_ds.class_counts()
    print(f"[Dataset] Train: {len(train_ds)} | "
          f"Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"[Dataset] Class distribution (train): {counts}")

    return train_loader, val_loader, test_loader, train_ds.class_weights()


# ─── Quick sanity check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    tl, vl, tel, cw = build_loaders()
    imgs, lbls = next(iter(tl))
    print(f"Batch shape   : {imgs.shape}")     # (32, 3, 224, 224)
    print(f"Labels        : {lbls}")
    print(f"Class weights : {cw}")