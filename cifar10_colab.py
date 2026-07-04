"""
CIFAR-10 Image Classification with CNN - Google Colab Version
=============================================================
This script contains all the code for training a CNN on CIFAR-10
and comparing CPU vs GPU training performance.

To use in Google Colab:
1. Open Google Colab (colab.research.google.com)
2. Create a new notebook
3. Go to Runtime > Change runtime type > Select GPU
4. Copy each section (marked with # %%) into separate cells
5. Run cells sequentially
"""

# %% [markdown]
# # 🧠 CIFAR-10 Image Classification with CNN
# **Compare CPU vs GPU Training Performance**
#
# This notebook trains a Convolutional Neural Network on the CIFAR-10 dataset
# and benchmarks CPU vs GPU training speed. Make sure you have a GPU runtime
# enabled: **Runtime → Change runtime type → GPU**.

# %%
# ============================================================================
# CELL 1: Setup & Installation
# ============================================================================
# Install dependencies (already available in Colab, but ensures correct versions)
# and import all required libraries.

# !pip install torch torchvision matplotlib --quiet

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import time
import copy

print("╔══════════════════════════════════════════════════════════════╗")
print("║             CIFAR-10 CNN — Environment Check                ║")
print("╠══════════════════════════════════════════════════════════════╣")
print(f"║  PyTorch version  : {torch.__version__:<39}║")
print(f"║  Torchvision ver  : {torchvision.__version__:<39}║")
print(f"║  CUDA available   : {str(torch.cuda.is_available()):<39}║")

if torch.cuda.is_available():
    print(f"║  CUDA version     : {torch.version.cuda:<39}║")
    print(f"║  GPU device       : {torch.cuda.get_device_name(0):<39}║")
    gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
    print(f"║  GPU memory       : {f'{gpu_mem:.1f} GB':<39}║")
else:
    print("║  ⚠️  No GPU detected — GPU cells will be skipped          ║")

print("╚══════════════════════════════════════════════════════════════╝")


# %%
# ============================================================================
# CELL 2: Model Definition
# ============================================================================
# CNN architecture with 3 convolutional blocks followed by fully-connected
# layers. Uses BatchNorm for stable training and Dropout for regularization.
#
# Architecture:
#   Conv Block 1: 3  → 32  channels  (32x32 → 16x16)
#   Conv Block 2: 32 → 64  channels  (16x16 → 8x8)
#   Conv Block 3: 64 → 128 channels  (8x8   → 4x4)
#   FC: 128*4*4 → 256 → 10

class CIFAR10CNN(nn.Module):
    """Convolutional Neural Network for CIFAR-10 classification."""

    def __init__(self):
        super(CIFAR10CNN, self).__init__()

        # --- Convolutional Block 1: 3 → 32 channels ---
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # --- Convolutional Block 2: 32 → 64 channels ---
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # --- Convolutional Block 3: 64 → 128 channels ---
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # --- Pooling ---
        self.pool = nn.MaxPool2d(2, 2)

        # --- Fully Connected Layers ---
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

        # --- Regularization ---
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.3)

    def forward(self, x):
        # Block 1: Conv → BN → ReLU → Pool  (32x32 → 16x16)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # Block 2: Conv → BN → ReLU → Pool  (16x16 → 8x8)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # Block 3: Conv → BN → ReLU → Pool  (8x8 → 4x4)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers with dropout
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x


# --- Print model summary ---
_model_preview = CIFAR10CNN()
total_params = sum(p.numel() for p in _model_preview.parameters())
trainable_params = sum(p.numel() for p in _model_preview.parameters() if p.requires_grad)

print("╔══════════════════════════════════════════════════════════════╗")
print("║                    Model Architecture                      ║")
print("╠══════════════════════════════════════════════════════════════╣")
print(_model_preview)
print("╠══════════════════════════════════════════════════════════════╣")
print(f"║  Total parameters     : {total_params:>12,}                      ║")
print(f"║  Trainable parameters : {trainable_params:>12,}                      ║")
print("╚══════════════════════════════════════════════════════════════╝")
del _model_preview


# %%
# ============================================================================
# CELL 3: Data Loading
# ============================================================================
# Load CIFAR-10 with data augmentation for training (RandomCrop, HorizontalFlip)
# and standard normalization using CIFAR-10 channel-wise mean/std.

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# CIFAR-10 normalization statistics (per-channel mean and std)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# --- Training transforms with augmentation ---
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

# --- Test transforms (no augmentation) ---
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

# --- Download and load datasets ---
BATCH_SIZE = 128

train_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=train_transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=test_transform
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
)

print("╔══════════════════════════════════════════════════════════════╗")
print("║                     Dataset Summary                        ║")
print("╠══════════════════════════════════════════════════════════════╣")
print(f"║  Training samples : {len(train_dataset):>6,}                                ║")
print(f"║  Test samples     : {len(test_dataset):>6,}                                ║")
print(f"║  Batch size       : {BATCH_SIZE:>6}                                ║")
print(f"║  Train batches    : {len(train_loader):>6}                                ║")
print(f"║  Test batches     : {len(test_loader):>6}                                ║")
print(f"║  Classes          : {len(CIFAR10_CLASSES):>6}                                ║")
print("╚══════════════════════════════════════════════════════════════╝")

# --- Visualize 16 sample images in a 4×4 grid ---
def imshow_grid(images, labels, title="Sample Training Images"):
    """Display a grid of images with their class labels."""
    # Un-normalize for display
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for i in range(16):
        ax = axes[i // 4][i % 4]
        img = images[i].permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(CIFAR10_CLASSES[labels[i]], fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    plt.show()

# Grab a batch and show the first 16 images
sample_images, sample_labels = next(iter(train_loader))
imshow_grid(sample_images[:16], sample_labels[:16])


# %%
# ============================================================================
# CELL 4: Training Functions
# ============================================================================
# Core training and evaluation loops used by both CPU and GPU training cells.

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.

    Returns:
        tuple: (average_loss, accuracy_percent, elapsed_seconds)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.time()

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    elapsed = time.time() - start_time
    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy, elapsed


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate the model on the test set.

    Returns:
        tuple: (average_loss, accuracy_percent)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


print("✅ Training functions defined: train_one_epoch(), evaluate()")


# %%
# ============================================================================
# CELL 5: Training on CPU (3 epochs)
# ============================================================================
# We limit CPU training to 3 epochs because it is significantly slower than
# GPU training. This is enough to establish a per-epoch timing baseline for
# the CPU vs GPU speed comparison.

NUM_EPOCHS_CPU = 3  # Limited to 3 epochs — CPU training is slow!

device_cpu = torch.device('cpu')

# Fresh model, optimizer, and loss for CPU training
model_cpu = CIFAR10CNN().to(device_cpu)
criterion_cpu = nn.CrossEntropyLoss()
optimizer_cpu = optim.Adam(model_cpu.parameters(), lr=0.001)

# Storage for metrics
cpu_train_losses = []
cpu_test_losses = []
cpu_train_accs = []
cpu_test_accs = []
cpu_epoch_times = []

print("╔══════════════════════════════════════════════════════════════╗")
print("║              Training on CPU — 3 Epochs                    ║")
print("╠══════════════════════════════════════════════════════════════╣")
print("║  Epoch │ Train Loss │ Train Acc │ Test Acc  │ Time (s)      ║")
print("║  ──────┼────────────┼───────────┼───────────┼─────────      ║")

for epoch in range(1, NUM_EPOCHS_CPU + 1):
    train_loss, train_acc, epoch_time = train_one_epoch(
        model_cpu, train_loader, criterion_cpu, optimizer_cpu, device_cpu
    )
    test_loss, test_acc = evaluate(model_cpu, test_loader, criterion_cpu, device_cpu)

    cpu_train_losses.append(train_loss)
    cpu_test_losses.append(test_loss)
    cpu_train_accs.append(train_acc)
    cpu_test_accs.append(test_acc)
    cpu_epoch_times.append(epoch_time)

    print(f"║  {epoch:>4}  │   {train_loss:.4f}   │  {train_acc:5.2f}%  │  {test_acc:5.2f}%  │ {epoch_time:7.1f}s      ║")

cpu_total_time = sum(cpu_epoch_times)
print("╠══════════════════════════════════════════════════════════════╣")
print(f"║  Total CPU training time: {cpu_total_time:>7.1f}s                         ║")
print(f"║  Best test accuracy:      {max(cpu_test_accs):>6.2f}%                         ║")
print("╚══════════════════════════════════════════════════════════════╝")


# %%
# ============================================================================
# CELL 6: Training on GPU (10 epochs)
# ============================================================================
# Full training run on GPU. If no GPU is available, this cell will print a
# warning and skip training.

NUM_EPOCHS_GPU = 10

if not torch.cuda.is_available():
    print("⚠️  CUDA is not available. Skipping GPU training.")
    print("   Go to Runtime → Change runtime type → GPU, then re-run.")
    model_gpu = None
    gpu_train_losses = []
    gpu_test_losses = []
    gpu_train_accs = []
    gpu_test_accs = []
    gpu_epoch_times = []
else:
    device_gpu = torch.device('cuda')

    # Fresh model, optimizer, and loss for GPU training
    model_gpu = CIFAR10CNN().to(device_gpu)
    criterion_gpu = nn.CrossEntropyLoss()
    optimizer_gpu = optim.Adam(model_gpu.parameters(), lr=0.001)

    # Storage for metrics
    gpu_train_losses = []
    gpu_test_losses = []
    gpu_train_accs = []
    gpu_test_accs = []
    gpu_epoch_times = []

    print("╔══════════════════════════════════════════════════════════════╗")
    print(f"║         Training on GPU ({torch.cuda.get_device_name(0)})          ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  Epoch │ Train Loss │ Train Acc │ Test Acc  │ Time (s)      ║")
    print("║  ──────┼────────────┼───────────┼───────────┼─────────      ║")

    for epoch in range(1, NUM_EPOCHS_GPU + 1):
        train_loss, train_acc, epoch_time = train_one_epoch(
            model_gpu, train_loader, criterion_gpu, optimizer_gpu, device_gpu
        )
        test_loss, test_acc = evaluate(model_gpu, test_loader, criterion_gpu, device_gpu)

        gpu_train_losses.append(train_loss)
        gpu_test_losses.append(test_loss)
        gpu_train_accs.append(train_acc)
        gpu_test_accs.append(test_acc)
        gpu_epoch_times.append(epoch_time)

        print(f"║  {epoch:>4}  │   {train_loss:.4f}   │  {train_acc:5.2f}%  │  {test_acc:5.2f}%  │ {epoch_time:7.1f}s      ║")

    gpu_total_time = sum(gpu_epoch_times)
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Total GPU training time: {gpu_total_time:>7.1f}s                         ║")
    print(f"║  Best test accuracy:      {max(gpu_test_accs):>6.2f}%                         ║")
    print("╚══════════════════════════════════════════════════════════════╝")


# %%
# ============================================================================
# CELL 7: Results Comparison & Visualization
# ============================================================================
# Compare CPU vs GPU training speed and plot training curves. The speedup
# factor is computed using the average per-epoch time from the first 3 epochs
# (the overlapping range).

# --- Compute speedup ---
if len(gpu_epoch_times) >= 3 and len(cpu_epoch_times) >= 3:
    avg_cpu_time = np.mean(cpu_epoch_times[:3])
    avg_gpu_time = np.mean(gpu_epoch_times[:3])
    speedup = avg_cpu_time / avg_gpu_time if avg_gpu_time > 0 else float('inf')

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║                CPU vs GPU — Speed Comparison               ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Avg CPU time/epoch (first 3): {avg_cpu_time:>7.2f}s                    ║")
    print(f"║  Avg GPU time/epoch (first 3): {avg_gpu_time:>7.2f}s                    ║")
    print(f"║  ─────────────────────────────────────────                   ║")
    print(f"║  🚀 GPU Speedup: {speedup:>5.1f}x faster                            ║")
    print("╚══════════════════════════════════════════════════════════════╝")
else:
    print("⚠️  Cannot compare — need both CPU and GPU results.")

# --- Colors ---
CPU_COLOR = '#FF6B6B'
GPU_COLOR = '#4ECDC4'

# --- Dark theme plots ---
plt.style.use('dark_background')
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('CPU vs GPU Training Comparison', fontsize=16, fontweight='bold', color='white')

# ---- Subplot 1: Training Loss ----
ax1 = axes[0]
ax1.plot(range(1, len(cpu_train_losses) + 1), cpu_train_losses,
         color=CPU_COLOR, marker='o', linewidth=2, label='CPU')
if gpu_train_losses:
    ax1.plot(range(1, len(gpu_train_losses) + 1), gpu_train_losses,
             color=GPU_COLOR, marker='s', linewidth=2, label='GPU')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Training Loss', fontsize=12)
ax1.set_title('Training Loss', fontsize=13, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# ---- Subplot 2: Test Accuracy ----
ax2 = axes[1]
ax2.plot(range(1, len(cpu_test_accs) + 1), cpu_test_accs,
         color=CPU_COLOR, marker='o', linewidth=2, label='CPU')
if gpu_test_accs:
    ax2.plot(range(1, len(gpu_test_accs) + 1), gpu_test_accs,
             color=GPU_COLOR, marker='s', linewidth=2, label='GPU')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Test Accuracy (%)', fontsize=12)
ax2.set_title('Test Accuracy', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

# ---- Subplot 3: Bar Chart — Time per Epoch ----
ax3 = axes[2]
bar_width = 0.35
# Use the overlapping epoch range (first 3)
n_compare = min(len(cpu_epoch_times), len(gpu_epoch_times)) if gpu_epoch_times else len(cpu_epoch_times)
x = np.arange(1, n_compare + 1)

ax3.bar(x - bar_width / 2, cpu_epoch_times[:n_compare],
        bar_width, color=CPU_COLOR, label='CPU', alpha=0.9)
if gpu_epoch_times:
    ax3.bar(x + bar_width / 2, gpu_epoch_times[:n_compare],
            bar_width, color=GPU_COLOR, label='GPU', alpha=0.9)
ax3.set_xlabel('Epoch', fontsize=12)
ax3.set_ylabel('Time (seconds)', fontsize=12)
ax3.set_title('Time per Epoch', fontsize=13, fontweight='bold')
ax3.set_xticks(x)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()


# %%
# ============================================================================
# CELL 8: Sample Predictions
# ============================================================================
# Show a 4×4 grid of test images with model predictions. Correct predictions
# are shown in green, incorrect ones in red. Uses the GPU-trained model if
# available, otherwise falls back to the CPU-trained model.

# Pick the best available model
if model_gpu is not None:
    pred_model = model_gpu
    pred_device = torch.device('cuda')
    print("Using GPU-trained model for predictions.")
else:
    pred_model = model_cpu
    pred_device = device_cpu
    print("Using CPU-trained model for predictions (no GPU model available).")

pred_model.eval()

# Grab a batch of test images
test_images, test_labels = next(iter(test_loader))
test_images_dev = test_images.to(pred_device)

with torch.no_grad():
    outputs = pred_model(test_images_dev)
    _, predicted = outputs.max(1)

predicted = predicted.cpu()

# Un-normalize images for display
mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
display_images = test_images[:16] * std + mean
display_images = torch.clamp(display_images, 0, 1)

# Plot 4×4 prediction grid
fig, axes = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle('Model Predictions on Test Set', fontsize=16, fontweight='bold')

for i in range(16):
    ax = axes[i // 4][i % 4]
    img = display_images[i].permute(1, 2, 0).numpy()
    ax.imshow(img)

    true_label = CIFAR10_CLASSES[test_labels[i]]
    pred_label = CIFAR10_CLASSES[predicted[i]]
    is_correct = (predicted[i] == test_labels[i])

    title_color = 'limegreen' if is_correct else 'red'
    title_text = f"Pred: {pred_label}\nTrue: {true_label}"
    ax.set_title(title_text, fontsize=9, color=title_color, fontweight='bold')
    ax.axis('off')

plt.tight_layout()
plt.show()

# Count correct predictions in the batch
batch_correct = (predicted[:16] == test_labels[:16]).sum().item()
print(f"\n✅ Correct: {batch_correct}/16  ({100.0 * batch_correct / 16:.1f}%)")


# %%
# ============================================================================
# CELL 9: Save Model
# ============================================================================
# Save the best model's state_dict so it can be downloaded from Colab or
# loaded later for inference.

# Choose the best model to save
if model_gpu is not None:
    save_model = model_gpu
    best_acc = max(gpu_test_accs) if gpu_test_accs else 0.0
    trained_on = "GPU"
else:
    save_model = model_cpu
    best_acc = max(cpu_test_accs) if cpu_test_accs else 0.0
    trained_on = "CPU"

save_path = 'cifar10_cnn_best.pth'
torch.save(save_model.state_dict(), save_path)

print("╔══════════════════════════════════════════════════════════════╗")
print("║                   Model Saved Successfully                 ║")
print("╠══════════════════════════════════════════════════════════════╣")
print(f"║  File           : {save_path:<41}║")
print(f"║  Trained on     : {trained_on:<41}║")
print(f"║  Best test acc  : {f'{best_acc:.2f}%':<41}║")
print(f"║  Parameters     : {f'{sum(p.numel() for p in save_model.parameters()):,}':<41}║")
print("╠══════════════════════════════════════════════════════════════╣")
print("║  To download in Colab:                                     ║")
print("║    from google.colab import files                          ║")
print("║    files.download('cifar10_cnn_best.pth')                  ║")
print("╚══════════════════════════════════════════════════════════════╝")

print("\n🎉 All done! You've trained a CNN on CIFAR-10 and compared CPU vs GPU.")
