
import torch
import torch.nn as nn
import csv

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ================================================
# 1. PROJECT CONFIGURATION
# ================================================

PROGRAM_DIR = Path(__file__).resolve().parent

DATA_DIR = PROGRAM_DIR / "data"

OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ================================================
# 2. DATA PREPROCESSING
# ================================================

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# ================================================
# 3. LOAD CIFAR-10 DATASET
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
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))


# ================================================
# 4. DEFINE RESIDUAL BLOCK
# ================================================

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        # First convolution
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second convolution
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # Skip connection
        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        else:
            self.shortcut = nn.Identity()


    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Residual connection
        out = out + identity

        out = self.relu(out)

        return out


# ================================================
# 5. DEFINE RESIDUAL CNN
# ================================================

class ResidualCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.layer1 = ResidualBlock(3, 32, stride=2)

        self.layer2 = ResidualBlock(32, 64, stride=2)

        self.layer3 = ResidualBlock(64, 128, stride=2)

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 4 * 4, 256),

            nn.ReLU(inplace=True),

            nn.Dropout(0.3),

            nn.Linear(256, 10)
        )


    def forward(self, x):

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.classifier(x)

        return x


# ================================================
# 6. INITIALIZE MODEL
# ================================================

model = ResidualCNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nResidual CNN initialized successfully!")


# ================================================
# 7. TRAINING CONFIGURATION
# ================================================

NUM_EPOCHS = 5

history = []


# ================================================
# 8. TRAINING AND EVALUATION
# ================================================

for epoch in range(NUM_EPOCHS):

    # Training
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


    # Testing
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


    # Display results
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
    OUTPUT_DIR / "residual_cnn.pth"
)

with open(
    OUTPUT_DIR / "residual_cnn_results.csv",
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
print("RESIDUAL CNN TRAINING COMPLETED!")
print("Model saved successfully.")
print("Results saved successfully.")
print("================================")
