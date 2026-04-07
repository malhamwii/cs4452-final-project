from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_class_distribution(counts: dict, figure_path: Path) -> None:
    splits = ["train", "val", "test"]
    ai_counts = [counts.get(split, {}).get("ai", 0) for split in splits]
    real_counts = [counts.get(split, {}).get("real", 0) for split in splits]

    x = np.arange(len(splits))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, ai_counts, width, label="AI", color="#4C78A8")
    plt.bar(x + width / 2, real_counts, width, label="Real", color="#F58518")
    plt.xticks(x, [s.title() for s in splits])
    plt.ylabel("Image Count")
    plt.title("Class Distribution by Split")
    plt.legend()
    plt.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path)
    plt.close()


def plot_training_curves(history: dict, model_name: str, output_dir: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    plt.plot(epochs, history["val_loss"], label="Val Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name.title()} Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Acc", marker="o")
    plt.plot(epochs, history["val_acc"], label="Val Acc", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name.title()} Accuracy")
    plt.legend()

    plt.tight_layout()
    out_path = output_dir / f"training_curves_{model_name}.png"
    plt.savefig(out_path)
    plt.close()


def plot_validation_accuracy_comparison(training_summary: dict, figure_path: Path) -> None:
    labels = ["basic", "advanced"]
    vals = [
        training_summary.get("basic", {}).get("best_val_acc", 0.0),
        training_summary.get("advanced", {}).get("best_val_acc", 0.0),
    ]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, vals, color=["#54A24B", "#E45756"])
    plt.ylim(0, 1)
    plt.ylabel("Best Validation Accuracy")
    plt.title("Model Comparison (Validation)")
    plt.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path)
    plt.close()


def plot_robustness_summary(robustness_summary: dict, figure_path: Path) -> None:
    corruptions = ["blur", "noise", "resize"]
    basic_scores = [robustness_summary.get("basic", {}).get(c, 0.0) for c in corruptions]
    advanced_scores = [robustness_summary.get("advanced", {}).get(c, 0.0) for c in corruptions]

    x = np.arange(len(corruptions))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, basic_scores, width, label="Basic", color="#72B7B2")
    plt.bar(x + width / 2, advanced_scores, width, label="Advanced", color="#B279A2")
    plt.xticks(x, [c.title() for c in corruptions])
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Robustness Comparison Across Corruptions")
    plt.legend()
    plt.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path)
    plt.close()
