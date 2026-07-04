"""
CIFAR-10 Convolutional Neural Network Model.

This module defines a CNN architecture designed for the CIFAR-10 image
classification benchmark. The network processes 32×32 RGB images
(input shape: [B, 3, 32, 32]) and outputs logits for 10 classes.

Architecture overview
---------------------
- **Block 1**: Conv2d(3→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
- **Block 2**: Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
- **Block 3**: Conv2d(64→128, 3×3) → BatchNorm → ReLU → MaxPool(2×2)
- Flatten → Dropout(0.5) → Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→10)

After three 2×2 max-pool operations the spatial dimensions shrink from
32×32 → 16×16 → 8×8 → 4×4, giving a flattened feature vector of
128 × 4 × 4 = 2048.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["CIFAR10CNN"]


class CIFAR10CNN(nn.Module):
    """CNN classifier for the CIFAR-10 dataset.

    Parameters
    ----------
    num_classes : int, optional
        Number of output classes (default: 10).

    Examples
    --------
    >>> model = CIFAR10CNN()
    >>> x = torch.randn(1, 3, 32, 32)
    >>> logits = model(x)
    >>> logits.shape
    torch.Size([1, 10])
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()

        # ── Convolutional Block 1 ──────────────────────────────────────
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # ── Convolutional Block 2 ──────────────────────────────────────
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # ── Convolutional Block 3 ──────────────────────────────────────
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # ── Classifier Head ───────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    # ------------------------------------------------------------------ #
    #  Forward pass                                                       #
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute a forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor
            Input batch of shape ``[B, 3, 32, 32]``.

        Returns
        -------
        torch.Tensor
            Raw logits of shape ``[B, num_classes]``.
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x

    # ------------------------------------------------------------------ #
    #  Utility helpers                                                    #
    # ------------------------------------------------------------------ #
    def count_parameters(self) -> int:
        """Return the total number of **trainable** parameters.

        Returns
        -------
        int
            Sum of ``numel()`` over all parameters with
            ``requires_grad=True``.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> None:
        """Print a human-readable summary of the architecture.

        The summary lists every named sub-module together with its
        output shape (estimated for a ``[1, 3, 32, 32]`` input) and
        the total number of trainable parameters.
        """
        separator = "=" * 65
        print(separator)
        print(f"{'CIFAR10CNN Architecture Summary':^65}")
        print(separator)
        print(f"\n{'Layer (type)':<40} {'Output Shape':<20}")
        print("-" * 60)

        # Trace through the network with a dummy input to capture shapes.
        device = next(self.parameters()).device
        x = torch.randn(1, 3, 32, 32, device=device)

        for name, block in [
            ("block1", self.block1),
            ("block2", self.block2),
            ("block3", self.block3),
            ("classifier", self.classifier),
        ]:
            x = block(x)
            shape_str = str(list(x.shape))
            print(f"  {name:<38} {shape_str:<20}")

        print("-" * 60)
        print(f"\n  Total trainable parameters: {self.count_parameters():,}")
        print(separator)
