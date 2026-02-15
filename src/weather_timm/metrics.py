import json
from typing import Dict, Any
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def evaluate_logits(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, Any]:
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    t = targets.cpu().numpy()
    acc = float(accuracy_score(t, preds))
    macro_f1 = float(f1_score(t, preds, average="macro"))
    cm = confusion_matrix(t, preds)
    return {"accuracy": acc, "macro_f1": macro_f1, "confusion_matrix": cm.tolist()}

def save_json(path: str, obj: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
