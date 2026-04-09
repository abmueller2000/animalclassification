"""
GradCAM visualizations comparing all three models on the same images.
Generates side-by-side heatmaps for the paper.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import DEVICE, MODELS_DIR, GRADCAM_DIR, METRICS_DIR, IMAGE_SIZE, DATA_DIR
from models import get_model


def get_target_layer(model, model_key):
    """Get the appropriate target layer for GradCAM depending on architecture."""
    if model_key == "resnet50":
        # Last conv block
        return [model.layer4[-1]]
    elif model_key == "efficientnetv2_s":
        # Last conv block in EfficientNetV2
        return [model.conv_head]
    elif model_key == "vit_b_16":
        # Last transformer block's LayerNorm
        return [model.blocks[-1].norm1]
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
    """Generate side-by-side GradCAM for all 3 models on the same images."""
    model_keys = ["resnet50", "efficientnetv2_s", "vit_b_16"]
    model_display_names = ["ResNet-50", "EfficientNetV2-S", "ViT-B/16"]

    # Load all three models
    models = {}
    cam_objects = {}
    for key in model_keys:
        model = get_model(key)
        model.load_state_dict(
            torch.load(MODELS_DIR / f"{key}_best.pth", weights_only=True, map_location="cpu")
        )
        model.eval()
        target_layer = get_target_layer(model, key)
        models[key] = model
        cam_objects[key] = GradCAM(model=model, target_layers=target_layer)

    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    for img_idx, (img_path, true_label) in enumerate(zip(image_paths, true_labels)):
        input_tensor, rgb_img = load_image(img_path)
        true_class = class_names[true_label]

        # Create figure: original + 3 GradCAM heatmaps
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Original image
        axes[0].imshow(rgb_img)
        axes[0].set_title(f"Original\n({true_class})", fontsize=12, fontweight='bold')
        axes[0].axis('off')

        for col, (key, display_name) in enumerate(zip(model_keys, model_display_names)):
            cam = cam_objects[key]
            targets = [ClassifierOutputTarget(true_label)]

            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]
            cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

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

    # Clean up CAM objects
    for cam in cam_objects.values():
        del cam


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
