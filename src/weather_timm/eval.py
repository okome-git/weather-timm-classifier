import os, argparse
import torch
import timm
from tqdm import tqdm
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

from .config import load_config
from .utils import get_device, ensure_dir
from .data import build_transforms
from .metrics import save_json

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    ap.add_argument("--weights", type=str, default="outputs/best.pth")
    ap.add_argument("--split", type=str, default="val", choices=["val","test"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(str(cfg["train"].get("device", "auto")))
    outdir = ensure_dir(str(cfg["train"].get("output_dir", "outputs")))

    ckpt = torch.load(args.weights, map_location="cpu")
    class_names = ckpt["class_names"]
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    tf = build_transforms(model, cfg, is_training=False)

    root = cfg["data"]["root"]
    split_dir = cfg["data"].get("val_dir","val") if args.split=="val" else cfg["data"].get("test_dir","test")
    path = os.path.join(root, split_dir)

    ds = ImageFolder(path, transform=tf)
    loader = DataLoader(ds, batch_size=int(cfg.get("eval",{}).get("batch_size",64)), shuffle=False, num_workers=int(cfg["data"].get("num_workers",2)))

    y_true, y_pred = [], []
    for x, y in tqdm(loader, desc=f"eval:{args.split}"):
        x = x.to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1).cpu().tolist()
        y_pred += pred
        y_true += y.tolist()

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    save_json(os.path.join(outdir, f"report_{args.split}.json"), {"split": args.split, "report": report, "class_names": class_names, "confusion_matrix": cm.tolist()})

    fig = plt.figure(figsize=(6,6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix ({args.split})")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"confusion_matrix_{args.split}.png"), dpi=200)
    plt.close(fig)

    print("Saved report & confusion matrix to", outdir)

if __name__ == "__main__":
    main()
