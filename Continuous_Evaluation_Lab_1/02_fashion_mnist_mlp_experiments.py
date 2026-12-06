"""Fashion-MNIST MLP experiments for Deep Learning Lab Program 1.

Experiments included:
1. Momentum-based SGD and adaptive Adam with constant/cosine LR.
2. Overfitting and regularization: baseline, dropout, L2, augmentation,
   and early stopping.
3. Controlled comparison of a plain MLP and a residual MLP.

The script uses deterministic Fashion-MNIST subsets and writes CSV/PNG
results to Program_1/outputs.
"""

from __future__ import annotations

import copy
import csv
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# =====================================================================
# 1. CONFIGURATION
# =====================================================================
SEED = 42
BATCH_SIZE = 128
TRAIN_SUBSET_SIZE = 8_000
VALIDATION_SIZE = 2_000
TEST_SUBSET_SIZE = 2_000

OPTIMIZER_EPOCHS = 6
REGULARIZATION_EPOCHS = 10
ARCHITECTURE_EPOCHS = 10
EARLY_STOPPING_MAX_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 3

LEARNING_RATE_SGD = 0.05
LEARNING_RATE_ADAM = 0.001
L2_WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.50

PROGRAM_DIR = Path(__file__).resolve().parent
DATA_DIR = PROGRAM_DIR / "data"
OUTPUT_DIR = PROGRAM_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PIN_MEMORY = DEVICE.type == "cuda"


# =====================================================================
# 2. REPRODUCIBILITY
# =====================================================================
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()
print("Using device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================================
# 3. DATASET AND TRANSFORMS
# =====================================================================
# Fashion-MNIST is grayscale. These are commonly used dataset statistics.
NORMALIZE_MEAN = (0.2860,)
NORMALIZE_STD = (0.3530,)

clean_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

# Augmentation is applied only to training images.
augmented_transform = transforms.Compose([
    transforms.RandomCrop(28, padding=3),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

print("\nLoading Fashion-MNIST...")
train_clean_base = datasets.FashionMNIST(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=clean_transform,
)
train_augmented_base = datasets.FashionMNIST(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=augmented_transform,
)
test_base = datasets.FashionMNIST(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=clean_transform,
)

if TRAIN_SUBSET_SIZE + VALIDATION_SIZE > len(train_clean_base):
    raise ValueError("Training and validation subsets exceed dataset size.")
if TEST_SUBSET_SIZE > len(test_base):
    raise ValueError("TEST_SUBSET_SIZE exceeds Fashion-MNIST test size.")

split_generator = torch.Generator().manual_seed(SEED)
train_val_indices = torch.randperm(
    len(train_clean_base), generator=split_generator
).tolist()
train_indices = train_val_indices[:TRAIN_SUBSET_SIZE]
validation_indices = train_val_indices[
    TRAIN_SUBSET_SIZE:TRAIN_SUBSET_SIZE + VALIDATION_SIZE
]

test_generator = torch.Generator().manual_seed(SEED + 1)
test_indices = torch.randperm(
    len(test_base), generator=test_generator
)[:TEST_SUBSET_SIZE].tolist()

validation_dataset = Subset(train_clean_base, validation_indices)
test_dataset = Subset(test_base, test_indices)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

print("Training subset:", len(train_indices))
print("Validation subset:", len(validation_dataset))
print("Testing subset:", len(test_dataset))


def make_loaders(use_augmentation: bool = False, seed: int = SEED):
    """Create loaders using the same fixed train/validation/test indices."""
    training_base = train_augmented_base if use_augmentation else train_clean_base
    training_dataset = Subset(training_base, train_indices)

    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=PIN_MEMORY,
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=PIN_MEMORY,
    )
    return train_loader, validation_loader, test_loader


# =====================================================================
# 4. DEFINE PLAIN AND RESIDUAL MLP ARCHITECTURES
# =====================================================================
class PlainMLP(nn.Module):
    """Fully connected MLP with three hidden transformations."""

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc_in = nn.Linear(28 * 28, 256)
        self.fc1 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_out = nn.Linear(256, 10)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.dropout(F.relu(self.fc_in(x)))
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return self.fc_out(x)


class ResidualBlock(nn.Module):
    """Two-layer residual block: output = ReLU(F(x) + x)."""

    def __init__(self, features: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(features, features)
        self.fc2 = nn.Linear(features, features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        return F.relu(out + identity)


class ResidualMLP(nn.Module):
    """MLP that adds a skip connection around two fully connected layers."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc_in = nn.Linear(28 * 28, 256)
        self.residual_block = ResidualBlock(256)
        self.fc_out = nn.Linear(256, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = F.relu(self.fc_in(x))
        x = self.residual_block(x)
        return self.fc_out(x)


# =====================================================================
# 5. TRAINING AND EVALUATION UTILITIES
# =====================================================================
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=PIN_MEMORY)
            labels = labels.to(DEVICE, non_blocking=PIN_MEMORY)
            logits = model(images)
            loss = loss_function(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def create_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float = 0.0,
):
    name = optimizer_name.lower()
    if name == "sgd_momentum":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def run_experiment(
    *,
    experiment_name: str,
    group: str,
    model_type: str = "plain",
    optimizer_name: str = "adam",
    learning_rate: float = LEARNING_RATE_ADAM,
    schedule: str = "constant",
    epochs: int = 10,
    dropout: float = 0.0,
    weight_decay: float = 0.0,
    use_augmentation: bool = False,
    early_stopping: bool = False,
    patience: int = EARLY_STOPPING_PATIENCE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train one model, select best validation checkpoint, and test it."""
    set_seed(SEED)

    if model_type == "plain":
        model = PlainMLP(dropout=dropout).to(DEVICE)
    elif model_type == "residual":
        model = ResidualMLP().to(DEVICE)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    train_loader, validation_loader, test_loader = make_loaders(
        use_augmentation=use_augmentation,
        seed=SEED,
    )

    optimizer = create_optimizer(
        model,
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = None
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=learning_rate * 0.05,
        )
    elif schedule != "constant":
        raise ValueError(f"Unknown learning-rate schedule: {schedule}")

    loss_function = nn.CrossEntropyLoss()
    history: list[dict[str, Any]] = []
    best_validation_loss = float("inf")
    best_state = None
    best_row: dict[str, Any] | None = None
    epochs_without_improvement = 0
    stopped_early = False

    print("\n" + "=" * 68)
    print(f"Experiment: {experiment_name}")
    print(
        f"Model={model_type}, optimizer={optimizer_name}, "
        f"schedule={schedule}, augmentation={use_augmentation}, "
        f"dropout={dropout}, L2={weight_decay}"
    )
    print("=" * 68)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=PIN_MEMORY)
            labels = labels.to(DEVICE, non_blocking=PIN_MEMORY)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        train_loss = train_loss_total / train_total
        train_accuracy = 100.0 * train_correct / train_total
        validation_loss, validation_accuracy = evaluate(model, validation_loader)
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "group": group,
            "experiment": experiment_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "learning_rate": current_lr,
        }
        history.append(row)

        print(
            f"Epoch [{epoch:02d}/{epochs}] "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.2f}% "
            f"val_loss={validation_loss:.4f} "
            f"val_acc={validation_accuracy:.2f}% "
            f"lr={current_lr:.6g}"
        )

        # Save the best checkpoint using validation loss.
        if validation_loss < best_validation_loss - 1e-4:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_row = row.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # PyTorch schedulers are stepped after the epoch's optimizer updates.
        if scheduler is not None:
            scheduler.step()

        if early_stopping and epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"Early stopping: validation loss did not improve for "
                f"{patience} consecutive epochs."
            )
            break

    if best_state is None or best_row is None:
        raise RuntimeError(f"No checkpoint was produced for {experiment_name}.")

    # Evaluate test data only after selecting the checkpoint on validation data.
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(model, test_loader)

    model_path = MODEL_DIR / f"{experiment_name.lower()}.pth"
    torch.save(model.state_dict(), model_path)

    train_validation_gap = (
        best_row["train_accuracy"] - best_row["validation_accuracy"]
    )

    summary = {
        "group": group,
        "experiment": experiment_name,
        "model_type": model_type,
        "optimizer": optimizer_name,
        "schedule": schedule,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "augmentation": use_augmentation,
        "early_stopping": early_stopping,
        "stopped_early": stopped_early,
        "epochs_run": len(history),
        "best_epoch": best_row["epoch"],
        "best_train_loss": best_row["train_loss"],
        "best_train_accuracy": best_row["train_accuracy"],
        "best_validation_loss": best_row["validation_loss"],
        "best_validation_accuracy": best_row["validation_accuracy"],
        "train_validation_accuracy_gap": train_validation_gap,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "model_file": model_path.name,
    }

    print(
        f"Best epoch={summary['best_epoch']} | "
        f"test_loss={test_loss:.4f} | test_acc={test_accuracy:.2f}%"
    )
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return summary, history


# =====================================================================
# 6. RUN ALL REQUIRED EXPERIMENTS
# =====================================================================
all_summaries: list[dict[str, Any]] = []
all_histories: list[dict[str, Any]] = []


def execute(**kwargs) -> None:
    summary, history = run_experiment(**kwargs)
    all_summaries.append(summary)
    all_histories.extend(history)


# ---------------------------------------------------------------------
# A. Momentum-based vs adaptive optimizers, constant vs scheduled LR
# ---------------------------------------------------------------------
optimizer_experiments = [
    {
        "experiment_name": "SGD_Momentum_Constant",
        "group": "optimizer_lr",
        "optimizer_name": "sgd_momentum",
        "learning_rate": LEARNING_RATE_SGD,
        "schedule": "constant",
    },
    {
        "experiment_name": "SGD_Momentum_Cosine",
        "group": "optimizer_lr",
        "optimizer_name": "sgd_momentum",
        "learning_rate": LEARNING_RATE_SGD,
        "schedule": "cosine",
    },
    {
        "experiment_name": "Adam_Constant",
        "group": "optimizer_lr",
        "optimizer_name": "adam",
        "learning_rate": LEARNING_RATE_ADAM,
        "schedule": "constant",
    },
    {
        "experiment_name": "Adam_Cosine",
        "group": "optimizer_lr",
        "optimizer_name": "adam",
        "learning_rate": LEARNING_RATE_ADAM,
        "schedule": "cosine",
    },
]

for config in optimizer_experiments:
    execute(
        **config,
        model_type="plain",
        epochs=OPTIMIZER_EPOCHS,
    )


# ---------------------------------------------------------------------
# B. Overfitting and regularization experiments
# Each run changes one main regularization choice from the baseline.
# ---------------------------------------------------------------------
regularization_experiments = [
    {
        "experiment_name": "Baseline_No_Regularization",
        "group": "regularization",
    },
    {
        "experiment_name": "Dropout_0.5",
        "group": "regularization",
        "dropout": DROPOUT_RATE,
    },
    {
        "experiment_name": "L2_WeightDecay_1e-4",
        "group": "regularization",
        "weight_decay": L2_WEIGHT_DECAY,
    },
    {
        "experiment_name": "Data_Augmentation",
        "group": "regularization",
        "use_augmentation": True,
    },
    {
        "experiment_name": "Early_Stopping",
        "group": "regularization",
        "early_stopping": True,
    },
]

for config in regularization_experiments:
    execute(
        **config,
        model_type="plain",
        optimizer_name="adam",
        learning_rate=LEARNING_RATE_ADAM,
        schedule="constant",
        epochs=(
            EARLY_STOPPING_MAX_EPOCHS
            if config.get("early_stopping", False)
            else REGULARIZATION_EPOCHS
        ),
    )


# ---------------------------------------------------------------------
# C. Plain MLP vs residual MLP under the same training conditions
# ---------------------------------------------------------------------
execute(
    experiment_name="Plain_MLP",
    group="architecture",
    model_type="plain",
    optimizer_name="adam",
    learning_rate=LEARNING_RATE_ADAM,
    schedule="constant",
    epochs=ARCHITECTURE_EPOCHS,
)

execute(
    experiment_name="Residual_MLP",
    group="architecture",
    model_type="residual",
    optimizer_name="adam",
    learning_rate=LEARNING_RATE_ADAM,
    schedule="constant",
    epochs=ARCHITECTURE_EPOCHS,
)


# =====================================================================
# 7. SAVE CSV RESULTS
# =====================================================================
def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


save_csv(OUTPUT_DIR / "fashion_mnist_experiment_summary.csv", all_summaries)
save_csv(OUTPUT_DIR / "fashion_mnist_training_history.csv", all_histories)


# =====================================================================
# 8. CREATE COMPARISON GRAPHS
# =====================================================================
def plot_group_bar(
    summaries: list[dict[str, Any]],
    group: str,
    metric: str,
    title: str,
    output_name: str,
) -> None:
    rows = [row for row in summaries if row["group"] == group]
    labels = [row["experiment"].replace("_", "\n") for row in rows]
    values = [float(row[metric]) for row in rows]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(metric.replace("_", " ").title())
    plt.xticks(rotation=0)
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / output_name, dpi=200)
    plt.close()


plot_group_bar(
    all_summaries,
    "optimizer_lr",
    "test_accuracy",
    "Optimizer and Learning-Rate Schedule Comparison",
    "optimizer_lr_test_accuracy.png",
)
plot_group_bar(
    all_summaries,
    "regularization",
    "test_accuracy",
    "Regularization and Early-Stopping Comparison",
    "regularization_test_accuracy.png",
)
plot_group_bar(
    all_summaries,
    "architecture",
    "test_accuracy",
    "Plain MLP vs Residual MLP",
    "plain_vs_residual_mlp.png",
)


# Overfitting curves: show train and validation loss for the regularization runs.
regularization_names = {
    row["experiment"]
    for row in all_summaries
    if row["group"] == "regularization"
}
regularization_history = [
    row for row in all_histories
    if row["experiment"] in regularization_names
]

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for experiment_name in sorted(regularization_names):
    rows = sorted(
        [row for row in regularization_history if row["experiment"] == experiment_name],
        key=lambda row: row["epoch"],
    )
    epochs_list = [row["epoch"] for row in rows]
    axes[0].plot(
        epochs_list,
        [row["train_loss"] for row in rows],
        marker=".",
        label=experiment_name,
    )
    axes[1].plot(
        epochs_list,
        [row["validation_loss"] for row in rows],
        marker=".",
        label=experiment_name,
    )

axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].grid(True, alpha=0.3)
axes[1].set_title("Validation Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Cross-Entropy Loss")
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=8)
fig.suptitle("Overfitting and Regularization Investigation")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "overfitting_regularization_curves.png", dpi=200)
plt.close(fig)


# Learning-rate schedule curves.
fig, ax = plt.subplots(figsize=(9, 5))
for experiment_name in [
    "SGD_Momentum_Constant",
    "SGD_Momentum_Cosine",
    "Adam_Constant",
    "Adam_Cosine",
]:
    rows = sorted(
        [row for row in all_histories if row["experiment"] == experiment_name],
        key=lambda row: row["epoch"],
    )
    ax.plot(
        [row["epoch"] for row in rows],
        [row["learning_rate"] for row in rows],
        marker="o",
        label=experiment_name,
    )
ax.set_title("Constant vs Cosine Learning-Rate Schedules")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning Rate")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "learning_rate_schedules.png", dpi=200)
plt.close(fig)


# =====================================================================
# 9. PRINT FINAL SUMMARY
# =====================================================================
print("\n" + "=" * 90)
print("FINAL FASHION-MNIST EXPERIMENT SUMMARY")
print("=" * 90)
for row in all_summaries:
    print(
        f"{row['experiment']:30s} | "
        f"best val acc={row['best_validation_accuracy']:6.2f}% | "
        f"test acc={row['test_accuracy']:6.2f}% | "
        f"best epoch={row['best_epoch']:2d}/{row['epochs_run']:2d}"
    )

print("\nAll Fashion-MNIST experiments completed.")
print("Summary CSV:", OUTPUT_DIR / "fashion_mnist_experiment_summary.csv")
print("History CSV:", OUTPUT_DIR / "fashion_mnist_training_history.csv")
print("Graphs saved in:", OUTPUT_DIR)
print("Best model checkpoints saved in:", MODEL_DIR)
