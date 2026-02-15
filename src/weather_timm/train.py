import os, argparse
from typing import Dict, Any
import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import timm

from .config import load_config
from .utils import set_seed, get_device, ensure_dir
from .data import build_transforms, load_datasets, make_loaders
from .models import create_model
from .metrics import evaluate_logits, save_json

def train_one_epoch(model, loader, optimizer, criterion, device, amp=False, scaler=None):
    model.train()
    total = 0.0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if amp and scaler is not None:
            with autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        total += float(loss.item()) * x.size(0)
    return total / max(1, len(loader.dataset))

@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    logits_all, targets_all = [], []
    for x, y in tqdm(loader, desc="val", leave=False):
        x, y = x.to(device), y.to(device)
        logits_all.append(model(x))
        targets_all.append(y)
    logits = torch.cat(logits_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    return evaluate_logits(logits, targets)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    args = ap.parse_args()

    cfg: Dict[str, Any] = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg["train"].get("device", "auto")))
    outdir = ensure_dir(str(cfg["train"].get("output_dir", "outputs")))

    # temp model for transforms
    tmp = timm.create_model(cfg["model"]["name"], pretrained=bool(cfg["model"].get("pretrained", True)), num_classes=1000)
    train_tf = build_transforms(tmp, cfg, is_training=True)
    val_tf = build_transforms(tmp, cfg, is_training=False)

    train_ds, val_ds, class_names = load_datasets(cfg["data"], train_tf, val_tf)
    model, _ = create_model(cfg, class_names=class_names)
    model.to(device)

    train_loader, val_loader = make_loaders(train_ds, val_ds, cfg)

    ls = float(cfg["train"].get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=ls) if ls > 0 else nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"].get("lr", 5e-4)),
        weight_decay=float(cfg["train"].get("weight_decay", 0.05)),
    )

    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=amp)

    best = -1.0
    best_path = os.path.join(outdir, "best.pth")
    history = {"train_loss": [], "val_accuracy": [], "val_macro_f1": []}

    metric_name = str(cfg["train"].get("save_best_metric", "macro_f1"))

    for epoch in range(int(cfg["train"].get("epochs", 20))):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device, amp=amp, scaler=scaler)
        metrics = eval_one_epoch(model, val_loader, device)

        history["train_loss"].append(loss)
        history["val_accuracy"].append(metrics["accuracy"])
        history["val_macro_f1"].append(metrics["macro_f1"])

        score = float(metrics.get(metric_name, metrics["macro_f1"]))
        if score > best:
            best = score
            torch.save(
                {"model_name": cfg["model"]["name"], "state_dict": model.state_dict(), "class_names": class_names, "cfg": cfg},
                best_path,
            )

        print(f"Epoch {epoch+1}: loss={loss:.4f} val_acc={metrics['accuracy']:.4f} val_macro_f1={metrics['macro_f1']:.4f} best_{metric_name}={best:.4f}")

    # final save metrics (best ckpt on val)
    ckpt = torch.load(best_path, map_location="cpu")
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(ckpt["class_names"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    final = eval_one_epoch(model, val_loader, device)
    final["class_names"] = ckpt["class_names"]
    save_json(os.path.join(outdir, "metrics.json"), final)
    save_json(os.path.join(outdir, "history.json"), history)

if __name__ == "__main__":
    main()
