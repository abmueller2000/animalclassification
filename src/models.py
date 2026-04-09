"""
Model definitions for the three architectures.
All use ImageNet pretrained weights with the classification head replaced.
"""
import timm
import torch.nn as nn
from config import NUM_CLASSES


def get_model(model_key: str) -> nn.Module:
    """
    Create a pretrained model with a new classification head for 50 classes.

    Args:
        model_key: One of 'resnet50', 'efficientnetv2_s', 'vit_b_16'
    """
    if model_key == "resnet50":
        model = timm.create_model("resnet50", pretrained=True, num_classes=NUM_CLASSES)

    elif model_key == "efficientnetv2_s":
        model = timm.create_model("tf_efficientnetv2_s", pretrained=True, num_classes=NUM_CLASSES)

    elif model_key == "vit_b_16":
        model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=NUM_CLASSES)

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
