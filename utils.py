"""
Utility helpers for CIFAR-10 training and evaluation.

This module provides:

* **Data loading** – ``get_cifar10_dataloaders`` with standard augmentation.
* **Training** – ``train_one_epoch`` with wall-clock timing and batch logging.
* **Evaluation** – ``evaluate`` for computing loss and accuracy on a test set.
* **Visualization** – ``plot_training_results`` (CPU vs GPU comparison) and
  ``plot_sample_predictions`` (4×4 grid of predictions).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

__all__ = [
    "CIFAR10_CLASSES",
    "get_cifar10_dataloaders",
    "train_one_epoch",
    "evaluate",
    "plot_training_results",
    "plot_sample_predictions",
]

# ──────────────────────────────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────────────────────────────

CIFAR10_CLASSES: List[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# Normalization statistics computed on the CIFAR-10 training set.
_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD = (0.2023, 0.1994, 0.2010)


# ──────────────────────────────────────────────────────────────────────
#  Data loading
# ──────────────────────────────────────────────────────────────────────


def get_cifar10_dataloaders(
    batch_size: int = 128,
    num_workers: int = 2,
    data_dir: str = "./data",
) -> Tuple[DataLoader, DataLoader]:
    """Build CIFAR-10 training and test ``DataLoader`` instances.

    Training data is augmented with random crops and horizontal flips.
    Both splits are normalised with the channel-wise mean and standard
    deviation of the CIFAR-10 training set.

    Parameters
    ----------
    batch_size : int, optional
        Mini-batch size (default: 128).
    num_workers : int, optional
        Number of parallel data-loading workers (default: 2).
    data_dir : str, optional
        Root directory for downloading / caching the dataset
        (default: ``'./data'``).

    Returns
    -------
    tuple[DataLoader, DataLoader]
        ``(train_loader, test_loader)``
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────────────
#  Training
# ──────────────────────────────────────────────────────────────────────


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Train the model for a single epoch.

    Parameters
    ----------
    model : nn.Module
        The network to train.
    train_loader : DataLoader
        Training data loader.
    criterion : nn.Module
        Loss function (e.g. ``nn.CrossEntropyLoss``).
    optimizer : torch.optim.Optimizer
        Optimiser instance.
    device : torch.device
        Target device (``'cpu'`` or ``'cuda'``).

    Returns
    -------
    tuple[float, float, float]
        ``(average_loss, accuracy_percent, epoch_time_seconds)``
    """
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.time()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Log progress every 100 batches.
        if (batch_idx + 1) % 100 == 0:
            batch_loss = running_loss / (batch_idx + 1)
            batch_acc = 100.0 * correct / total
            print(
                f"  [Batch {batch_idx + 1:>4d}/{len(train_loader)}]  "
                f"Loss: {batch_loss:.4f}  Acc: {batch_acc:.2f}%"
            )

    epoch_time = time.time() - start_time
    avg_loss = running_loss / len(train_loader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy, epoch_time


# ──────────────────────────────────────────────────────────────────────
#  Evaluation
# ──────────────────────────────────────────────────────────────────────


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate the model on a test / validation set.

    Parameters
    ----------
    model : nn.Module
        The network to evaluate (switched to ``eval`` mode internally).
    test_loader : DataLoader
        Test data loader.
    criterion : nn.Module
        Loss function.
    device : torch.device
        Target device.

    Returns
    -------
    tuple[float, float]
        ``(average_loss, accuracy_percent)``
    """
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(test_loader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


# ──────────────────────────────────────────────────────────────────────
#  Plotting helpers
# ──────────────────────────────────────────────────────────────────────

# Colour palette.
_CPU_COLOR = "#FF6B6B"   # coral
_GPU_COLOR = "#4ECDC4"   # teal


def plot_training_results(
    cpu_history: Dict[str, List[float]],
    gpu_history: Dict[str, List[float]],
    save_path: str = "results/",
) -> None:
    """Create a three-panel comparison plot of CPU vs GPU training.

    Expected dictionary keys for both ``cpu_history`` and
    ``gpu_history``:

    * ``'train_loss'``  – list of per-epoch training losses.
    * ``'test_acc'``    – list of per-epoch test accuracies (%).
    * ``'epoch_time'``  – list of per-epoch wall-clock times (seconds).

    Parameters
    ----------
    cpu_history : dict[str, list[float]]
        Training metrics collected when training on the CPU.
    gpu_history : dict[str, list[float]]
        Training metrics collected when training on the GPU.
    save_path : str, optional
        Directory in which to save the figure (default: ``'results/'``).
        Created automatically if it does not exist.
    """
    os.makedirs(save_path, exist_ok=True)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs_cpu = range(1, len(cpu_history["train_loss"]) + 1)
    epochs_gpu = range(1, len(gpu_history["train_loss"]) + 1)

    # ── Plot 1: Training Loss ──────────────────────────────────────
    axes[0].plot(
        epochs_cpu, cpu_history["train_loss"],
        color=_CPU_COLOR, marker="o", linewidth=2, label="CPU",
    )
    axes[0].plot(
        epochs_gpu, gpu_history["train_loss"],
        color=_GPU_COLOR, marker="s", linewidth=2, label="GPU",
    )
    axes[0].set_title("Training Loss", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # ── Plot 2: Test Accuracy ──────────────────────────────────────
    axes[1].plot(
        epochs_cpu, cpu_history["test_acc"],
        color=_CPU_COLOR, marker="o", linewidth=2, label="CPU",
    )
    axes[1].plot(
        epochs_gpu, gpu_history["test_acc"],
        color=_GPU_COLOR, marker="s", linewidth=2, label="GPU",
    )
    axes[1].set_title("Test Accuracy", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # ── Plot 3: Time per Epoch (bar chart) ─────────────────────────
    bar_width = 0.35
    epochs_bar = np.arange(1, max(len(cpu_history["epoch_time"]),
                                   len(gpu_history["epoch_time"])) + 1)
    axes[2].bar(
        epochs_bar - bar_width / 2, cpu_history["epoch_time"],
        width=bar_width, color=_CPU_COLOR, label="CPU",
    )
    axes[2].bar(
        epochs_bar + bar_width / 2, gpu_history["epoch_time"],
        width=bar_width, color=_GPU_COLOR, label="GPU",
    )
    axes[2].set_title("Time per Epoch", fontsize=14, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Time (s)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(
        "CPU vs GPU Training Comparison",
        fontsize=16, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    save_file = os.path.join(save_path, "training_comparison.png")
    fig.savefig(save_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training comparison plot saved to {save_file}")


def plot_sample_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    save_path: str = "results/",
) -> None:
    """Display a 4×4 grid of test images with predicted labels.

    Correct predictions are shown in **green**; incorrect ones in
    **red**.

    Parameters
    ----------
    model : nn.Module
        Trained model (switched to ``eval`` mode internally).
    test_loader : DataLoader
        Test data loader.
    device : torch.device
        Target device.
    save_path : str, optional
        Directory in which to save the figure (default: ``'results/'``).
        Created automatically if it does not exist.
    """
    os.makedirs(save_path, exist_ok=True)

    model.eval()

    # Grab one batch of test images.
    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)

    with torch.no_grad():
        outputs = model(images)
        _, predicted = outputs.max(1)

    # Move tensors to CPU / NumPy for plotting.
    images_np = images.cpu().numpy()
    labels_np = labels.cpu().numpy()
    predicted_np = predicted.cpu().numpy()

    # Un-normalise images for display.
    mean = np.array(_CIFAR10_MEAN).reshape(3, 1, 1)
    std = np.array(_CIFAR10_STD).reshape(3, 1, 1)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))

    for idx, ax in enumerate(axes.flat):
        img = images_np[idx] * std + mean  # un-normalise
        img = np.clip(img, 0.0, 1.0)
        img = np.transpose(img, (1, 2, 0))  # CHW → HWH

        ax.imshow(img)
        ax.axis("off")

        pred_label = CIFAR10_CLASSES[predicted_np[idx]]
        true_label = CIFAR10_CLASSES[labels_np[idx]]
        is_correct = predicted_np[idx] == labels_np[idx]
        colour = "green" if is_correct else "red"

        ax.set_title(
            f"Pred: {pred_label}\nTrue: {true_label}",
            fontsize=9,
            color=colour,
            fontweight="bold",
        )

    fig.suptitle(
        "Sample Predictions", fontsize=16, fontweight="bold",
    )
    fig.tight_layout()

    save_file = os.path.join(save_path, "sample_predictions.png")
    fig.savefig(save_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Sample predictions plot saved to {save_file}")
