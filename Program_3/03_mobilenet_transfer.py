
import torch
import torch.nn as nn
import csv

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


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
# 2. CONFIGURATION
# ================================================

SEED = 42

TRAIN_SAMPLES = 5000
TEST_SAMPLES = 1000

BATCH_SIZE = 32
NUM_EPOCHS = 3

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ================================================
# 3. PRETRAINED MODEL WEIGHTS
# ================================================

weights = MobileNet_V2_Weights.DEFAULT

# ImageNet normalization values
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)


# ================================================
# 4. DATA PREPROCESSING
# ================================================

train_transform = transforms.Compose([

    transforms.Resize(232),

    transforms.RandomCrop(224),

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(mean, std)
])

test_transform = weights.transforms()


# ================================================
# 5. LOAD CIFAR-10 DATASET
# ================================================

train_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=True,
    download=False,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=test_transform
)

# Select reproducible subsets
generator = torch.Generator().manual_seed(SEED)

train_indices = torch.randperm(
    len(train_dataset),
    generator=generator
)[:TRAIN_SAMPLES].tolist()

test_indices = torch.randperm(
    len(test_dataset),
    generator=generator
)[:TEST_SAMPLES].tolist()

train_subset = Subset(train_dataset, train_indices)
test_subset = Subset(test_dataset, test_indices)

print("\nDataset loaded successfully!")
print("Training subset:", len(train_subset))
print("Testing subset:", len(test_subset))


# ================================================
# 6. FUNCTION TO CREATE MOBILENETV2
# ================================================

def create_model():

    model = mobilenet_v2(weights=weights)

    # Replace ImageNet classifier with CIFAR-10 classifier
    model.classifier[1] = nn.Linear(
        model.last_channel,
        10
    )

    return model.to(device)


# ================================================
# 7. TRAINING AND EVALUATION FUNCTION
# ================================================

def run_experiment(mode):

    print("\n================================")
    print("Experiment:", mode)
    print("================================")

    # Reset seed for reproducibility
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model = create_model()

    # Freeze all feature extraction layers first
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Partial fine-tuning:
    # Unfreeze the last five feature modules
    if mode == "partial":

        for layer in model.features[14:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    # All classifier parameters are trainable
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    # Count trainable parameters
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", trainable_params)

    # Create data loaders with the same shuffle seed
    shuffle_generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=shuffle_generator
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Different learning rates
    # Earlier frozen layers are excluded
    feature_params = [
        p for p in model.features.parameters()
        if p.requires_grad
    ]

    param_groups = []

    if feature_params:
        param_groups.append({
            "params": feature_params,
            "lr": 0.0001
        })

    param_groups.append({
        "params": model.classifier.parameters(),
        "lr": 0.001
    })

    optimizer = torch.optim.Adam(param_groups)

    criterion = nn.CrossEntropyLoss()

    history = []

    # ============================================
    # TRAINING LOOP
    # ============================================

    for epoch in range(NUM_EPOCHS):

        model.train()

        # Keep frozen feature layers in evaluation mode
        if mode == "frozen":
            model.features.eval()

        else:
            # Freeze batch-normalization running statistics
            # in the earlier frozen feature modules.
            for layer in model.features[:14]:
                layer.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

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

        # ========================================
        # TESTING
        # ========================================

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

        # ========================================
        # DISPLAY RESULTS
        # ========================================

        result = {
            "experiment": mode,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "trainable_parameters": trainable_params
        }

        history.append(result)

        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

        print(f"Train Loss: {train_loss:.4f}")

        print(f"Train Accuracy: {train_accuracy:.2f}%")

        print(f"Test Loss: {test_loss:.4f}")

        print(f"Test Accuracy: {test_accuracy:.2f}%")

    # ============================================
    # SAVE MODEL
    # ============================================

    model_path = OUTPUT_DIR / f"mobilenet_{mode}.pth"

    torch.save(
        model.state_dict(),
        model_path
    )

    print("\nModel saved:", model_path.name)

    return history


# ================================================
# 8. RUN BOTH EXPERIMENTS
# ================================================

all_results = []

# Experiment A: Frozen feature extraction
frozen_results = run_experiment("frozen")

all_results.extend(frozen_results)

# Experiment B: Partial fine-tuning
partial_results = run_experiment("partial")

all_results.extend(partial_results)


# ================================================
# 9. SAVE COMPARISON RESULTS
# ================================================

results_file = OUTPUT_DIR / "mobilenet_comparison.csv"

with open(results_file, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()

    writer.writerows(all_results)


print("\n================================")
print("TRANSFER LEARNING COMPLETED!")
print("Both experiments finished.")
print("Comparison results saved.")
print("================================")
