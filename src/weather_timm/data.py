import os
import torch
from typing import Dict, Any
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split

from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

def _count_images(root: str) -> int:
    exts = {".jpg",".jpeg",".png",".bmp",".webp"}
    n=0
    for dp,_,fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn.lower())[1] in exts:
                n+=1
    return n

def build_transforms(model, cfg: Dict[str, Any], is_training: bool):
    dc = resolve_data_config({}, model=model)
    img = int(cfg.get("model", {}).get("img_size", 224))
    dc["input_size"] = (3, img, img)

    if is_training:
        aug = cfg.get("augment", {})
        return create_transform(
            **dc,
            is_training=True,
            auto_augment=aug.get("auto_augment", None),
            re_prob=float(aug.get("random_erasing_prob", 0.0)),
            re_mode=str(aug.get("random_erasing_mode", "pixel")),
            re_count=int(aug.get("random_erasing_count", 1)),
            scale=(float(aug.get("crop_scale_min", 0.08)), float(aug.get("crop_scale_max", 1.0))),
        )
    return create_transform(**dc, is_training=False)

def load_datasets(data_cfg: Dict[str, Any], train_tf, val_tf):
    root = data_cfg["root"]
    train_path = os.path.join(root, data_cfg.get("train_dir","train"))
    val_path = os.path.join(root, data_cfg.get("val_dir","val"))

    train_full = ImageFolder(train_path, transform=train_tf)
    val_exists = os.path.isdir(val_path) and _count_images(val_path) > 0
    if val_exists:
        val_ds = ImageFolder(val_path, transform=val_tf)
        return train_full, val_ds, train_full.classes

    if not data_cfg.get("make_val_split_if_missing", True):
        raise FileNotFoundError(f"Validation set not found at: {val_path}")

    ratio = float(data_cfg.get("val_split_ratio", 0.2))
    idx = list(range(len(train_full)))
    strat = [train_full.targets[i] for i in idx]
    tr_idx, va_idx = train_test_split(idx, test_size=ratio, random_state=42, shuffle=True, stratify=strat)

    train_ds = Subset(train_full, tr_idx)
    # separate dataset instance for val transform
    train_for_val = ImageFolder(train_path, transform=val_tf)
    val_ds = Subset(train_for_val, va_idx)
    return train_ds, val_ds, train_full.classes

def make_loaders(train_ds, val_ds, cfg):
    nw = int(cfg["data"].get("num_workers", 2))
    train_bs = int(cfg["train"].get("batch_size", 32))
    eval_bs = int(cfg.get("eval", {}).get("batch_size", 64))

    # --- weighted sampler (handles Subset and ImageFolder) ---
    if hasattr(train_ds, "dataset"):  # Subset
        targets = [train_ds.dataset.targets[i] for i in train_ds.indices]
    else:
        targets = train_ds.targets

    class_count = torch.bincount(torch.tensor(targets))
    class_weight = 1.0 / torch.clamp(class_count.float(), min=1)
    sample_weight = class_weight[torch.tensor(targets)]
    sampler = WeightedRandomSampler(sample_weight, num_samples=len(sample_weight), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=train_bs, sampler=sampler, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=nw, pin_memory=True)
    return train_loader, val_loader
