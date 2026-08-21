"""Model factory: an ImageNet backbone with a single-logit head."""
import torch
import torch.nn as nn
from torchvision import models

BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


def build_model(arch: str = "resnet18", pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    if arch not in BACKBONES:
        raise ValueError(f"unknown arch {arch!r}; choose from {list(BACKBONES)}")
    ctor, weights = BACKBONES[arch]
    net = ctor(weights=weights if pretrained else None)

    # One logit: >0 means pneumonia. Keeps threshold tuning and Grad-CAM simple.
    if arch.startswith("resnet"):
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, 1))
    elif arch.startswith("densenet"):
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.classifier.in_features, 1))
    else:  # efficientnet
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.classifier[-1].in_features, 1))
    return net


def backbone_params(net: nn.Module, arch: str):
    """Everything except the classification head."""
    head = net.fc if arch.startswith("resnet") else net.classifier
    head_ids = {id(p) for p in head.parameters()}
    return [p for p in net.parameters() if id(p) not in head_ids]


def head_params(net: nn.Module, arch: str):
    head = net.fc if arch.startswith("resnet") else net.classifier
    return list(head.parameters())


def target_layer(net: nn.Module, arch: str):
    """Last conv feature map, used by Grad-CAM."""
    if arch.startswith("resnet"):
        return net.layer4[-1]
    if arch.startswith("densenet"):
        return net.features[-1]
    return net.features[-1]


def load_checkpoint(path: str, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = build_model(ckpt["arch"], pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device).eval()
    return net, ckpt
