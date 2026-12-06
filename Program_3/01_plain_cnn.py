
import torch
import torch.nn as nn
import csv

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ================================================
# 1. PROJECT PATHS
# ================================================

PROGRAM_DIR = Path(__file__).resolve().parent

DATA_DIR = PROGRAM_DIR / "data"

OUTPUT_DIR = PROGRAM_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ================================================
# 2. DEVICE CONFIGURATION
# ================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ================================================
# 3. DATA PREPROCESSING
# ================================================

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

# Training transformations with augmentation
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# Testing transformations without augmentation
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# ================================================
# 4. LOAD CIFAR-10 DATASET
# ================================================

train_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=test_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("\nDataset loaded successfully!")
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", train_dataset.classes)


# ================================================
# 5. DEFINE PLAIN CNN MODEL
# ================================================

class PlainCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),

            nn.Dropout(0.3),

            nn.Linear(256, 10)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# ================================================
# 6. INITIALIZE MODEL
# ================================================

model = PlainCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nPlain CNN model initialized!")


# ================================================
# 7. TRAINING CONFIGURATION
# ================================================

NUM_EPOCHS = 5

history = []


# ================================================
# 8. TRAIN AND EVALUATE MODEL
# ================================================

for epoch in range(NUM_EPOCHS):

    # -------- Training --------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    train_loss = running_loss / total

    train_accuracy = 100 * correct / total


    # -------- Testing --------

    model.eval()

    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            test_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    test_loss = test_loss / total

    test_accuracy = 100 * correct / total


    # -------- Display Results --------

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    })

    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")


# ================================================
# 9. SAVE MODEL AND RESULTS
# ================================================

torch.save(
    model.state_dict(),
    OUTPUT_DIR / "plain_cnn.pth"
)

with open(
    OUTPUT_DIR / "plain_cnn_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=history[0].keys()
    )

    writer.writeheader()

    writer.writerows(history)


print("\n================================")
print("TRAINING COMPLETED!")
print("Model saved successfully.")
print("Results saved successfully.")
print("================================")
