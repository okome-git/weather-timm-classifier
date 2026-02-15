from typing import Dict, Any, Tuple
import timm
import torch.nn as nn

def create_model(cfg: Dict[str, Any], class_names=None) -> Tuple[nn.Module, int]:
    mcfg = cfg["model"]
    name = mcfg["name"]
    pretrained = bool(mcfg.get("pretrained", True))

    if mcfg.get("num_classes","auto") == "auto":
        if class_names is None:
            raise ValueError("num_classes is auto but class_names is None")
        num_classes = len(class_names)
    else:
        num_classes = int(mcfg["num_classes"])

    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    return model, num_classes
