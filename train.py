"""
CIFAR-10 CNN Training Benchmark
================================

Main entry point for training a convolutional neural network on the CIFAR-10
dataset, with built-in benchmarking to compare CPU vs GPU training performance.

This script:
  - Trains a CIFAR10CNN model on both CPU and (optionally) CUDA GPU
  - Measures per-epoch and total training time for each device
  - Generates comparative training curves and sample prediction visualisations
  - Saves the best-performing model to disk

Usage:
    python train.py                         # defaults: 10 epochs, lr=0.001, bs=128
    python train.py --epochs 20 --lr 0.0005 --batch-size 64

Dependencies:
    model.py  – defines CIFAR10CNN architecture
    utils.py  – dataset loaders, training/eval loops, plotting helpers
"""

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from model import CIFAR10CNN
from utils import (
    get_cifar10_dataloaders,
    train_one_epoch,
    evaluate,
    plot_training_results,
    plot_sample_predictions,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in *model*."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _print_epoch_header() -> None:
    """Print the header row of the per-epoch results table."""
    print("╔═══════╦══════════════╦═══════════╦══════════════╦═══════════╦══════════╗")
    print("║ Epoch ║  Train Loss  ║ Train Acc ║  Test  Loss  ║ Test  Acc ║   Time   ║")
    print("╠═══════╬══════════════╬═══════════╬══════════════╬═══════════╬══════════╣")


def _print_epoch_row(epoch: int, train_loss: float, train_acc: float,
                     test_loss: float, test_acc: float, elapsed: float) -> None:
    """Print a single data row in the per-epoch results table."""
    print(
        f"║  {epoch:>3d}  "
        f"║   {train_loss:>8.4f}   "
        f"║ {train_acc:>7.2f}% "
        f"║   {test_loss:>8.4f}   "
        f"║ {test_acc:>7.2f}% "
        f"║ {elapsed:>6.1f}s  ║"
    )


def _print_epoch_footer() -> None:
    """Print the closing border of the per-epoch results table."""
    print("╚═══════╩══════════════╩═══════════╩══════════════╩═══════════╩══════════╝")


# ──────────────────────────────────────────────────────────────────────────────
# Core training routine
# ──────────────────────────────────────────────────────────────────────────────

def train_on_device(device_name: str,
                    num_epochs: int = 10,
                    lr: float = 0.001,
                    batch_size: int = 128) -> dict:
    """Train a fresh CIFAR10CNN on the specified device and return metrics.

    Parameters
    ----------
    device_name : str
        ``'cpu'`` or ``'cuda'``.
    num_epochs : int
        Number of training epochs.
    lr : float
        Learning rate for the Adam optimiser.
    batch_size : int
        Mini-batch size for data loaders.

    Returns
    -------
    dict
        Keys: ``train_losses``, ``test_losses``, ``train_accs``,
        ``test_accs``, ``epoch_times``, ``total_time``, ``model``.
    """
    device = torch.device(device_name)

    # ── Data -------------------------------------------------------------------
    train_loader, test_loader = get_cifar10_dataloaders(batch_size=batch_size)

    # ── Model / Optimiser / Scheduler -----------------------------------------
    model = CIFAR10CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # ── Metric accumulators ---------------------------------------------------
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    epoch_times = []

    icon = "🚀" if device_name == "cuda" else "🐢"
    print(f"\n{icon}  Training on {device_name.upper()} for {num_epochs} epochs …")
    _print_epoch_header()

    total_start = time.time()
    for epoch in range(1, num_epochs + 1):
        # Train (returns loss, accuracy, epoch_time)
        tr_loss, tr_acc, tr_time = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        # Evaluate
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)

        scheduler.step()

        # Store
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        epoch_times.append(tr_time)

        _print_epoch_row(epoch, tr_loss, tr_acc, te_loss, te_acc, tr_time)

    total_time = time.time() - total_start
    _print_epoch_footer()
    print(f"  ⏱  Total training time: {total_time:.1f}s\n")

    return {
        "train_losses": train_losses,
        "test_losses": test_losses,
        "train_accs": train_accs,
        "test_accs": test_accs,
        "epoch_times": epoch_times,
        "total_time": total_time,
        "model": model,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(num_epochs: int = 10, lr: float = 0.001, batch_size: int = 128) -> None:
    """Run the full CPU-vs-GPU benchmark pipeline."""

    # ── Banner ----------------------------------------------------------------
    print()
    print("╔══════════════════════════════════════════════╗")
    print("║     CIFAR-10 CNN Training Benchmark         ║")
    print("╚══════════════════════════════════════════════╝")

    # ── System info -----------------------------------------------------------
    print("\n📋  System Information")
    print(f"  • PyTorch version : {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"  • CUDA available  : {cuda_available}")
    if cuda_available:
        print(f"  • GPU device      : {torch.cuda.get_device_name(0)}")

    # ── Model summary ---------------------------------------------------------
    tmp_model = CIFAR10CNN()
    total_params = _count_parameters(tmp_model)
    print(f"\n🏗  Model: CIFAR10CNN  —  {total_params:,} trainable parameters")
    del tmp_model

    # ── Train on CPU ----------------------------------------------------------
    cpu_results = train_on_device("cpu", num_epochs=num_epochs,
                                  lr=lr, batch_size=batch_size)

    # ── Train on GPU (if available) -------------------------------------------
    gpu_results = None
    if cuda_available:
        gpu_results = train_on_device("cuda", num_epochs=num_epochs,
                                      lr=lr, batch_size=batch_size)
    else:
        print("\n⚠️  CUDA is not available – skipping GPU training.\n")

    # ── Comparative plots -----------------------------------------------------
    if gpu_results is not None:
        # Reformat result dicts to match the keys expected by plot_training_results
        cpu_plot = {
            "train_loss": cpu_results["train_losses"],
            "test_acc": cpu_results["test_accs"],
            "epoch_time": cpu_results["epoch_times"],
        }
        gpu_plot = {
            "train_loss": gpu_results["train_losses"],
            "test_acc": gpu_results["test_accs"],
            "epoch_time": gpu_results["epoch_times"],
        }
        plot_training_results(cpu_plot, gpu_plot)

    # ── Final summary table ---------------------------------------------------
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║               📊  Final Summary                        ║")
    print("╠══════════════════════════════════════════════════════════╣")

    cpu_time = cpu_results["total_time"]
    cpu_best = max(cpu_results["test_accs"])
    print(f"║  🐢 CPU total time      : {cpu_time:>8.1f}s                   ║")
    print(f"║  🐢 CPU best test acc   : {cpu_best:>7.2f}%                    ║")

    if gpu_results is not None:
        gpu_time = gpu_results["total_time"]
        gpu_best = max(gpu_results["test_accs"])
        speedup = cpu_time / gpu_time if gpu_time > 0 else float("inf")
        print(f"║  🚀 GPU total time      : {gpu_time:>8.1f}s                   ║")
        print(f"║  🚀 GPU best test acc   : {gpu_best:>7.2f}%                    ║")
        print(f"║  ⚡ Speedup (CPU/GPU)   : {speedup:>7.2f}×                     ║")

    print("╚══════════════════════════════════════════════════════════╝")

    # ── Sample predictions with the best model --------------------------------
    if gpu_results is not None:
        best_model = gpu_results["model"]
        best_device = torch.device("cuda")
    else:
        best_model = cpu_results["model"]
        best_device = torch.device("cpu")

    _, test_loader = get_cifar10_dataloaders(batch_size=batch_size)
    plot_sample_predictions(best_model, test_loader, best_device)

    # ── Save the best model ---------------------------------------------------
    os.makedirs("results", exist_ok=True)
    save_path = os.path.join("results", "best_model.pth")
    torch.save(best_model.state_dict(), save_path)
    print(f"\n✅  Best model saved to {save_path}")
    print("✅  Training benchmark complete!\n")


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CIFAR-10 CNN Training Benchmark — CPU vs GPU",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate for Adam optimiser (default: 0.001)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size (default: 128)",
    )
    args = parser.parse_args()

    main(num_epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)
