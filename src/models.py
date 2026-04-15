"""
Model definitions for the three architectures.
All use ImageNet pretrained weights with the classification head replaced.
Uses torchvision (PyTorch CDN) instead of timm (HuggingFace CDN).
"""
import torch.nn as nn
import torchvision.models as tv_models
from config import NUM_CLASSES


def get_model(model_key: str) -> nn.Module:
    """
    Create a pretrained model with a new classification head for 50 classes.

    Args:
        model_key: One of 'resnet50', 'efficientnetv2_s', 'vit_b_16'
    """
    if model_key == "resnet50":
        model = tv_models.resnet50(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    elif model_key == "efficientnetv2_s":
        model = tv_models.efficientnet_v2_s(weights="IMAGENET1K_V1")
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    elif model_key == "vit_b_16":
        model = tv_models.vit_b_16(weights="IMAGENET1K_V1")
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)

    else:
        raise ValueError(f"Unknown model: {model_key}")

    return model


def get_model_info(model: nn.Module) -> dict:
    """Count parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "total_params_M": round(total / 1e6, 1),
    }


if __name__ == "__main__":
    for key in ["resnet50", "efficientnetv2_s", "vit_b_16"]:
        model = get_model(key)
        info = get_model_info(model)
        print(f"{key}: {info['total_params_M']}M params")
