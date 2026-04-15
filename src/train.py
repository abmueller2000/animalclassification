"""
Training and evaluation pipeline.
Identical training conditions for all three models (fair comparison).
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import numpy as np

from config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    MODELS_DIR, METRICS_DIR
)
from dataset import get_dataloaders
from models import get_model, get_model_info


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc="  Val", leave=False):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    total = len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')

    return running_loss / total, acc, f1, all_preds, all_labels


def measure_inference_time(model, loader, device, n_batches=10):
    """Measure average inference time per image."""
    model.eval()
    times = []
    count = 0

    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            if i >= n_batches:
                break
            images = images.to(device)

            # Sync for MPS/CUDA timing accuracy
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(images)

            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append(end - start)
            count += images.size(0)

    total_time = sum(times)
    per_image_ms = (total_time / count) * 1000
    return per_image_ms


def train_model(model_key: str, resume: bool = True):
    """Full training loop for one model."""
    print(f"\n{'='*60}")
    print(f"Training: {model_key}")
    print(f"{'='*60}")

    # Data
    train_loader, val_loader, class_names = get_dataloaders()

    # Model
    model = get_model(model_key)
    info = get_model_info(model)
    print(f"Parameters: {info['total_params_M']}M")

    # Resume from checkpoint if available
    checkpoint_path = MODELS_DIR / f"{model_key}_best.pth"
    if resume and checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True, map_location="cpu"))
        print(f"Resumed from checkpoint: {checkpoint_path.name}")

    model = model.to(DEVICE)
    print(f"Device: {DEVICE}")

    # Training setup — IDENTICAL for all models
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    # Training loop
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}

    train_start = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )
        val_loss, val_acc, val_f1, _, _ = evaluate(
            model, val_loader, criterion, DEVICE
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(f"  Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODELS_DIR / f"{model_key}_best.pth")
            print(f"  -> Saved best model (acc: {val_acc:.4f})")

    total_train_time = time.time() - train_start

    # Load best model for final evaluation
    model.load_state_dict(torch.load(MODELS_DIR / f"{model_key}_best.pth", weights_only=True))
    val_loss, val_acc, val_f1, all_preds, all_labels = evaluate(
        model, val_loader, criterion, DEVICE
    )

    # Inference timing
    inference_ms = measure_inference_time(model, val_loader, DEVICE)

    # Classification report and confusion matrix
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)

    # Save results
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "model": model_key,
        "params_M": info["total_params_M"],
        "best_val_acc": val_acc,
        "best_val_f1": val_f1,
        "total_train_time_s": round(total_train_time, 1),
        "inference_ms_per_image": round(inference_ms, 2),
        "history": history,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }

    with open(METRICS_DIR / f"{model_key}_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n--- {model_key} Summary ---")
    print(f"  Best Val Acc:  {val_acc:.4f}")
    print(f"  Best Val F1:   {val_f1:.4f}")
    print(f"  Train Time:    {total_train_time/60:.1f} min")
    print(f"  Inference:     {inference_ms:.2f} ms/image")
    print(f"  Parameters:    {info['total_params_M']}M")

    return model, results


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Train a specific model: python train.py resnet50
        model_key = sys.argv[1]
        train_model(model_key)
    else:
        # Train all three (skip if results already exist)
        all_results = {}
        for model_key in ["resnet50", "efficientnetv2_s", "vit_b_16"]:
            results_file = METRICS_DIR / f"{model_key}_results.json"
            if results_file.exists():
                print(f"\n>>> Skipping {model_key} (results already exist)")
                with open(results_file) as f:
                    all_results[model_key] = json.load(f)
                continue
            _, results = train_model(model_key)
            all_results[model_key] = results

        # Save comparison summary
        summary = {}
        for k, r in all_results.items():
            summary[k] = {
                "accuracy": r["best_val_acc"],
                "f1": r["best_val_f1"],
                "params_M": r["params_M"],
                "train_time_min": round(r["total_train_time_s"] / 60, 1),
                "inference_ms": r["inference_ms_per_image"],
            }

        with open(METRICS_DIR / "comparison_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        print(f"{'Model':<20} {'Acc':>8} {'F1':>8} {'Params':>8} {'Train':>10} {'Infer':>10}")
        print("-"*60)
        for k, s in summary.items():
            print(f"{k:<20} {s['accuracy']:>8.4f} {s['f1']:>8.4f} {s['params_M']:>7.1f}M {s['train_time_min']:>8.1f}m {s['inference_ms']:>8.2f}ms")
