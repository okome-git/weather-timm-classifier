import argparse
from typing import List
import torch, timm
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default="outputs/best.pth")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--unknown_threshold", type=float, default=0.0)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.weights, map_location="cpu")
    class_names: List[str] = ckpt["class_names"]
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    dc = resolve_data_config({}, model=model)
    tf = create_transform(**dc, is_training=False)

    img = Image.open(args.image).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)[0]
        prob = torch.softmax(logits, dim=0)
        conf, idx = torch.max(prob, dim=0)
        conf = float(conf.item()); idx = int(idx.item())

    if args.unknown_threshold > 0 and conf < args.unknown_threshold:
        print(f"unknown (conf={conf:.4f} < {args.unknown_threshold})")
        return

    k = min(args.topk, len(class_names))
    vals, inds = torch.topk(prob, k=k)
    for v, i in zip(vals.tolist(), inds.tolist()):
        print(f"{class_names[i]}: {v:.4f}")

if __name__ == "__main__":
    main()
