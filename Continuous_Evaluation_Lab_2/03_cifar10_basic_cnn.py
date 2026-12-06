"""Train a basic CNN on CIFAR-10 loaded from the Hugging Face Hub."""

import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ID = "uoft-cs/cifar10"
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.001
VALIDATION_FRACTION = 0.10
RANDOM_SEED = 42
NUM_WORKERS = 0  # Safe default for Windows.

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HFCIFAR10Dataset(Dataset):
    """Small PyTorch adapter around a Hugging Face image Dataset split."""

    def __init__(self, hf_split, transform=None):
        self.hf_split = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.hf_split)

    def __getitem__(self, index):
        sample = self.hf_split[index]
        # The uoft-cs/cifar10 Hub repository uses the column name `img`.
        image = sample["img"].convert("RGB")
        label = int(sample["label"])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class BasicCIFARCNN(nn.Module):
    """A compact CNN with three convolutional feature-extraction blocks."""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.30),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders():
    print(f"Loading CIFAR-10 from Hugging Face Hub: {DATASET_ID}")
    hf_dataset = load_dataset(DATASET_ID)
    hf_train = hf_dataset["train"]
    hf_test = hf_dataset["test"]

    # Read class labels from the dataset's ClassLabel feature if available.
    label_feature = hf_train.features["label"]
    class_names = getattr(label_feature, "names", None)
    if not class_names:
        class_names = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ]

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    evaluation_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_base = HFCIFAR10Dataset(hf_train, transform=train_transform)
    validation_base = HFCIFAR10Dataset(hf_train, transform=evaluation_transform)
    test_dataset = HFCIFAR10Dataset(hf_test, transform=evaluation_transform)

    total_train = len(hf_train)
    indices = torch.randperm(
        total_train,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    ).tolist()
    validation_size = int(total_train * VALIDATION_FRACTION)
    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]

    train_dataset = Subset(train_base, training_indices)
    validation_dataset = Subset(validation_base, validation_indices)

    pin_memory = DEVICE.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    print("Dataset loaded successfully.")
    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Testing images:", len(test_dataset))
    print("Classes:", class_names)

    return train_loader, validation_loader, test_loader, class_names


def run_epoch(model, loader, criterion, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    if total == 0:
        raise RuntimeError("The DataLoader returned no samples.")

    return total_loss / total, 100.0 * correct / total


def save_model_card(class_names, test_accuracy, best_epoch):
    card = f"""---
library_name: pytorch
pipeline_tag: image-classification
datasets:
  - uoft-cs/cifar10
tags:
  - cifar10
  - convolutional-neural-network
---

# Basic CNN for CIFAR-10

## Model description

A compact convolutional neural network implemented in PyTorch for ten-class
image classification on CIFAR-10. The model contains convolution, batch
normalization, ReLU, max-pooling, dropout, and fully connected layers.

## Intended use

Educational demonstration for a Deep Learning Lab assignment. It is intended
for classifying images from the CIFAR-10 benchmark, not for safety-critical use.

## Dataset

Dataset repository: [{DATASET_ID}](https://huggingface.co/datasets/{DATASET_ID})

The experiment uses the dataset's training split, with 10% reserved for
validation, and the official test split for final evaluation.

## Training procedure

- Framework: PyTorch
- Device used: {DEVICE}
- Batch size: {BATCH_SIZE}
- Epochs configured: {EPOCHS}
- Learning rate: {LEARNING_RATE}
- Best validation epoch: {best_epoch}
- Test accuracy: {test_accuracy:.2f}%

## Labels

{', '.join(class_names)}

## Limitations

This is a compact educational baseline. Results depend on the training
configuration, random seed, runtime environment, and dataset version.
"""
    card_path = OUTPUT_DIR / "model_card.md"
    card_path.write_text(card, encoding="utf-8")
    print("Local model card saved to:", card_path)


def main() -> None:
    set_seed(RANDOM_SEED)
    print("Using device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, validation_loader, test_loader, class_names = make_loaders()

    model = BasicCIFARCNN(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    history = []
    best_validation_accuracy = -1.0
    best_epoch = 0
    best_model_path = OUTPUT_DIR / "cifar10_basic_cnn_best.pth"

    for epoch in range(EPOCHS):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, criterion
        )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        result = {
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }
        history.append(result)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Learning rate: {current_lr:.6f}")
        print(f"Train loss: {train_loss:.4f} | Train accuracy: {train_accuracy:.2f}%")
        print(
            f"Validation loss: {validation_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.2f}%"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)

    # Restore the checkpoint with the best validation accuracy before testing.
    model.load_state_dict(torch.load(
        best_model_path, map_location=DEVICE, weights_only=True
    ))
    test_loss, test_accuracy = run_epoch(model, test_loader, criterion)

    csv_path = OUTPUT_DIR / "cifar10_training_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    train_acc = [row["train_accuracy"] for row in history]
    val_acc = [row["validation_accuracy"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["validation_loss"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_acc, marker="o", label="Training")
    axes[0].plot(epochs, val_acc, marker="o", label="Validation")
    axes[0].set_title("CIFAR-10 Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_losses, marker="o", label="Training")
    axes[1].plot(epochs, val_losses, marker="o", label="Validation")
    axes[1].set_title("CIFAR-10 Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = OUTPUT_DIR / "cifar10_training_curves.png"
    fig.savefig(plot_path, dpi=200)
    plt.show()
    plt.close(fig)

    save_model_card(class_names, test_accuracy, best_epoch)

    print("\n========================================")
    print("CIFAR-10 CNN TRAINING COMPLETED")
    print(f"Best validation accuracy: {best_validation_accuracy:.2f}%")
    print(f"Best epoch: {best_epoch}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print("Saved model:", best_model_path)
    print("Saved results:", csv_path)
    print("Saved plot:", plot_path)
    print("========================================")


if __name__ == "__main__":
    main()
