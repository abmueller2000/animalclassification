"""
Generate plots and tables for the paper from saved metrics.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from config import METRICS_DIR, RESULTS_DIR


def load_all_results():
    results = {}
    for f in sorted(METRICS_DIR.glob("*_results.json")):
        with open(f) as fh:
            data = json.load(fh)
        results[data["model"]] = data
    return results


def plot_training_curves(results: dict):
    """Plot train/val loss and accuracy curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"resnet50": "#e74c3c", "efficientnetv2_s": "#2ecc71", "vit_b_16": "#3498db"}
    labels = {"resnet50": "ResNet-50", "efficientnetv2_s": "EfficientNetV2-S", "vit_b_16": "ViT-B/16"}

    for key, data in results.items():
        epochs = range(1, len(data["history"]["train_loss"]) + 1)
        color = colors.get(key, "gray")
        label = labels.get(key, key)

        axes[0].plot(epochs, data["history"]["train_loss"], '--', color=color, alpha=0.5)
        axes[0].plot(epochs, data["history"]["val_loss"], '-', color=color, label=label)

        axes[1].plot(epochs, data["history"]["train_acc"], '--', color=color, alpha=0.5)
        axes[1].plot(epochs, data["history"]["val_acc"], '-', color=color, label=label)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training (dashed) vs Validation (solid) Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training (dashed) vs Validation (solid) Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: training_curves.png")


def plot_confusion_matrices(results: dict):
    """Plot confusion matrices for all three models."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    labels_map = {"resnet50": "ResNet-50", "efficientnetv2_s": "EfficientNetV2-S", "vit_b_16": "ViT-B/16"}

    for ax, (key, data) in zip(axes, results.items()):
        cm = np.array(data["confusion_matrix"])
        # Normalize
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f"{labels_map.get(key, key)}\n(Acc: {data['best_val_acc']:.1%})", fontsize=13)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.colorbar(im, ax=axes, shrink=0.8, label="Recall")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: confusion_matrices.png")


def plot_comparison_bar(results: dict):
    """Bar chart comparing key metrics."""
    models = list(results.keys())
    labels_map = {"resnet50": "ResNet-50", "efficientnetv2_s": "EfficientNetV2-S", "vit_b_16": "ViT-B/16"}
    display_names = [labels_map.get(m, m) for m in models]
    colors = ["#e74c3c", "#2ecc71", "#3498db"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    # Accuracy
    accs = [results[m]["best_val_acc"] for m in models]
    axes[0].bar(display_names, accs, color=colors)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Validation Accuracy")
    axes[0].set_ylim(min(accs) - 0.05, 1.0)
    for i, v in enumerate(accs):
        axes[0].text(i, v + 0.005, f"{v:.1%}", ha='center', fontweight='bold')

    # F1
    f1s = [results[m]["best_val_f1"] for m in models]
    axes[1].bar(display_names, f1s, color=colors)
    axes[1].set_ylabel("Macro F1")
    axes[1].set_title("Validation F1 Score")
    axes[1].set_ylim(min(f1s) - 0.05, 1.0)
    for i, v in enumerate(f1s):
        axes[1].text(i, v + 0.005, f"{v:.3f}", ha='center', fontweight='bold')

    # Training time
    times = [results[m]["total_train_time_s"] / 60 for m in models]
    axes[2].bar(display_names, times, color=colors)
    axes[2].set_ylabel("Minutes")
    axes[2].set_title("Total Training Time")
    for i, v in enumerate(times):
        axes[2].text(i, v + 0.3, f"{v:.1f}m", ha='center', fontweight='bold')

    # Inference speed
    infer = [results[m]["inference_ms_per_image"] for m in models]
    axes[3].bar(display_names, infer, color=colors)
    axes[3].set_ylabel("ms / image")
    axes[3].set_title("Inference Time")
    for i, v in enumerate(infer):
        axes[3].text(i, v + 0.05, f"{v:.1f}ms", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comparison_bars.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: comparison_bars.png")


def print_latex_table(results: dict):
    """Print a LaTeX-formatted comparison table."""
    labels_map = {"resnet50": "ResNet-50", "efficientnetv2_s": "EfficientNetV2-S", "vit_b_16": "ViT-B/16"}

    print("\n% LaTeX table for paper")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Comparison of model performance on AWA2 (50 animal classes)}")
    print("\\begin{tabular}{lccccr}")
    print("\\hline")
    print("Model & Params (M) & Accuracy & F1 & Train (min) & Infer (ms) \\\\")
    print("\\hline")
    for key, data in results.items():
        name = labels_map.get(key, key)
        print(f"{name} & {data['params_M']} & {data['best_val_acc']:.4f} & "
              f"{data['best_val_f1']:.4f} & {data['total_train_time_s']/60:.1f} & "
              f"{data['inference_ms_per_image']:.1f} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")


if __name__ == "__main__":
    results = load_all_results()
    if not results:
        print("No results found. Run train.py first.")
        exit(1)

    print(f"Found results for: {list(results.keys())}")
    plot_training_curves(results)
    plot_confusion_matrices(results)
    plot_comparison_bar(results)
    print_latex_table(results)
    print("\nAll plots saved to results/")
