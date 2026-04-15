"""
Explainability visualizations comparing all three models on the same images.
- GradCAM for ResNet-50 and EfficientNetV2-S (CNN-native)
- Attention Rollout for ViT-B/16 (transformer-native)
Generates side-by-side heatmaps for the paper.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import DEVICE, MODELS_DIR, GRADCAM_DIR, METRICS_DIR, IMAGE_SIZE, DATA_DIR
from models import get_model


# ---------------------------------------------------------------------------
# Attention Rollout for ViT
# ---------------------------------------------------------------------------

class AttentionRollout:
    """
    Computes Attention Rollout (Abnar & Zuidema, 2020) for torchvision ViT.
    Recursively multiplies attention maps across layers, treating residual
    connections as identity matrices added to attention weights.
    """

    def __init__(self, model, head_fusion="mean", discard_ratio=0.1):
        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        self.attentions = []
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        """Hook into each encoder block's self_attention to capture attention weights.
        Torchvision ViT calls self_attention with need_weights=False by default,
        so we monkey-patch each block's forward to enable it."""
        for block in self.model.encoder.layers:
            # Patch the encoder block to pass need_weights=True
            original_forward = block.forward

            def make_patched_forward(blk, orig_fwd):
                def patched_forward(input):
                    torch._assert(input.dim() == 3, f"Expected (batch, seq, hidden), got {input.shape}")
                    x = blk.ln_1(input)
                    x, attn_weights = blk.self_attention(x, x, x, need_weights=True, average_attn_weights=False)
                    x = blk.dropout(x)
                    x = x + input

                    y = blk.ln_2(x)
                    y = blk.mlp(y)
                    return x + y
                return patched_forward

            block.forward = make_patched_forward(block, original_forward)

            hook = block.self_attention.register_forward_hook(self._save_attention)
            self._hooks.append(hook)

    def _save_attention(self, module, input, output):
        """Forward hook — capture attention weights from MultiheadAttention.
        With average_attn_weights=False: shape (batch, num_heads, seq_len, seq_len)."""
        attn_weights = output[1]
        if attn_weights is not None:
            self.attentions.append(attn_weights.detach().cpu())

    def rollout(self, input_tensor):
        """Run forward pass and compute attention rollout map."""
        self.attentions = []
        with torch.no_grad():
            output = self.model(input_tensor)

        # Stack all layers: (num_layers, batch, heads, tokens, tokens)
        result = None
        for attention in self.attentions:
            # Fuse heads
            if self.head_fusion == "mean":
                attn = attention.mean(dim=1)  # (batch, tokens, tokens)
            elif self.head_fusion == "max":
                attn = attention.max(dim=1)[0]
            elif self.head_fusion == "min":
                attn = attention.min(dim=1)[0]

            # Discard low-attention values (noise reduction)
            flat = attn.view(attn.size(0), -1)
            threshold = flat.quantile(self.discard_ratio, dim=-1, keepdim=True)
            flat[flat < threshold] = 0

            # Add identity matrix for residual connection
            I = torch.eye(attn.size(-1)).unsqueeze(0).expand_as(attn)
            attn = (attn + I) / 2

            # Re-normalize rows
            attn = attn / attn.sum(dim=-1, keepdim=True)

            # Multiply through layers
            if result is None:
                result = attn
            else:
                result = torch.bmm(attn, result)

        # Extract CLS token's attention to all patches (skip CLS->CLS)
        mask = result[0, 0, 1:]  # (num_patches,)

        # Reshape to spatial grid
        grid_size = int(mask.shape[0] ** 0.5)  # 14 for ViT-B/16 @ 224px
        mask = mask.reshape(grid_size, grid_size).numpy()

        # Normalize to [0, 1]
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)

        return mask, output

    def cleanup(self):
        for hook in self._hooks:
            hook.remove()


# ---------------------------------------------------------------------------
# GradCAM helpers for CNNs
# ---------------------------------------------------------------------------


def get_target_layer(model, model_key):
    """Get the appropriate target layer for GradCAM depending on architecture."""
    if model_key == "resnet50":
        # Last conv block
        return [model.layer4[-1]]
    elif model_key == "efficientnetv2_s":
        # Last conv block in EfficientNetV2 (torchvision)
        return [model.features[-1]]
    elif model_key == "vit_b_16":
        # Last transformer block's LayerNorm (torchvision)
        return [model.encoder.layers[-1].ln_1]
    else:
        raise ValueError(f"Unknown model: {model_key}")


def load_image(img_path: str):
    """Load and preprocess a single image. Returns both tensor and raw numpy."""
    raw_img = Image.open(img_path).convert('RGB')

    # For GradCAM overlay — need float32 [0, 1] numpy array
    display_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
    ])
    display_img = display_transform(raw_img)
    rgb_img = np.array(display_img, dtype=np.float32) / 255.0

    # For model input
    model_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = model_transform(raw_img).unsqueeze(0)

    return input_tensor, rgb_img


def generate_comparison(image_paths: list, true_labels: list, class_names: list):
    """Generate side-by-side heatmaps for all 3 models on the same images.
    Uses GradCAM for CNNs (ResNet, EfficientNet) and Attention Rollout for ViT."""
    cnn_keys = ["resnet50", "efficientnetv2_s"]
    vit_key = "vit_b_16"
    model_keys = cnn_keys + [vit_key]
    model_display_names = {
        "resnet50": "ResNet-50\n(GradCAM)",
        "efficientnetv2_s": "EfficientNetV2-S\n(GradCAM)",
        "vit_b_16": "ViT-B/16\n(Attn Rollout)",
    }

    # Load all three models
    models = {}
    cam_objects = {}
    attn_rollout = None

    for key in model_keys:
        model = get_model(key)
        model.load_state_dict(
            torch.load(MODELS_DIR / f"{key}_best.pth", weights_only=True, map_location="cpu")
        )
        model.eval()
        models[key] = model

        if key in cnn_keys:
            target_layer = get_target_layer(model, key)
            cam_objects[key] = GradCAM(model=model, target_layers=target_layer)
        else:
            attn_rollout = AttentionRollout(model, head_fusion="mean", discard_ratio=0.1)

    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    for img_idx, (img_path, true_label) in enumerate(zip(image_paths, true_labels)):
        input_tensor, rgb_img = load_image(img_path)
        true_class = class_names[true_label]

        # Create figure: original + 3 heatmaps
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Original image
        axes[0].imshow(rgb_img)
        axes[0].set_title(f"Original\n({true_class})", fontsize=12, fontweight='bold')
        axes[0].axis('off')

        for col, key in enumerate(model_keys):
            display_name = model_display_names[key]

            if key in cnn_keys:
                # GradCAM for CNNs
                cam = cam_objects[key]
                targets = [ClassifierOutputTarget(true_label)]
                grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
                heatmap = grayscale_cam[0, :]
            else:
                # Attention Rollout for ViT
                rollout_mask, _ = attn_rollout.rollout(input_tensor)
                # Resize from 14x14 to 224x224
                heatmap = np.array(Image.fromarray(rollout_mask).resize(
                    (IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC
                ))

            cam_image = show_cam_on_image(rgb_img, heatmap, use_rgb=True)

            # Get model's prediction
            with torch.no_grad():
                output = models[key](input_tensor)
                probs = torch.softmax(output, dim=1)
                pred_idx = output.argmax(1).item()
                confidence = probs[0, pred_idx].item()
                pred_class = class_names[pred_idx]

            axes[col + 1].imshow(cam_image)
            correct = "✓" if pred_idx == true_label else "✗"
            axes[col + 1].set_title(
                f"{display_name}\nPred: {pred_class} ({confidence:.1%}) {correct}",
                fontsize=11,
            )
            axes[col + 1].axis('off')

        plt.tight_layout()
        save_name = f"gradcam_{true_class.replace(' ', '_')}_{img_idx}.png"
        plt.savefig(GRADCAM_DIR / save_name, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_name}")

    # Clean up
    for cam in cam_objects.values():
        del cam
    if attn_rollout:
        attn_rollout.cleanup()


def select_demo_images(class_names: list, n_per_group: int = 2):
    """Select interesting images for GradCAM demos."""
    # Groups of similar species (the interesting comparisons)
    interesting_groups = {
        "big_cats": ["lion", "leopard", "bobcat"],
        "primates": ["gorilla", "chimpanzee", "spider+monkey"],
        "bears": ["grizzly+bear", "polar+bear"],
        "dogs": ["dalmatian", "german+shepherd", "collie", "chihuahua"],
        "large_mammals": ["elephant", "hippopotamus", "rhinoceros"],
        "marine": ["killer+whale", "blue+whale", "dolphin", "seal", "walrus"],
    }

    image_paths = []
    labels = []

    random.seed(42)

    for group_name, species_list in interesting_groups.items():
        for species in species_list:
            if species not in class_names:
                # Handle name format differences
                species_clean = species.replace('+', ' ')
                matches = [i for i, c in enumerate(class_names) if species_clean in c.lower()]
                if not matches:
                    print(f"  Warning: '{species}' not found in classes")
                    continue
                class_idx = matches[0]
            else:
                class_idx = class_names.index(species)

            # Find images for this class
            class_dir = DATA_DIR / class_names[class_idx]
            if not class_dir.exists():
                # Try with + format
                class_dir = DATA_DIR / species
                if not class_dir.exists():
                    print(f"  Warning: directory not found for '{species}'")
                    continue

            imgs = sorted([
                str(p) for p in class_dir.iterdir()
                if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
            ])

            # Pick a few random samples
            selected = random.sample(imgs, min(n_per_group, len(imgs)))
            image_paths.extend(selected)
            labels.extend([class_idx] * len(selected))

    return image_paths, labels


if __name__ == "__main__":
    # Load class names from saved results
    results_files = list(METRICS_DIR.glob("*_results.json"))
    if not results_files:
        print("No trained models found. Run train.py first.")
        exit(1)

    with open(results_files[0]) as f:
        data = json.load(f)
    class_names = data["class_names"]

    print("Selecting demo images...")
    image_paths, labels = select_demo_images(class_names)
    print(f"Selected {len(image_paths)} images for GradCAM")

    print("\nGenerating GradCAM comparisons...")
    generate_comparison(image_paths, labels, class_names)
    print("\nDone! Check results/gradcam/")
