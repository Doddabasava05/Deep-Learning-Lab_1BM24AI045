
import csv
import matplotlib.pyplot as plt
from pathlib import Path

PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"


def read_results(filename):

    path = OUTPUT_DIR / filename

    with open(path, "r") as file:
        return list(csv.DictReader(file))


# Load CNN results
plain = read_results("plain_cnn_results.csv")[-1]
residual = read_results("residual_cnn_results.csv")[-1]

# Load transfer learning results
mobilenet = read_results("mobilenet_comparison.csv")

frozen = [
    row for row in mobilenet
    if row["experiment"] == "frozen"
][-1]

partial = [
    row for row in mobilenet
    if row["experiment"] == "partial"
][-1]


# ================================================
# GRAPH 1: PLAIN CNN VS RESIDUAL CNN
# ================================================

models = ["Plain CNN", "Residual CNN"]

test_accuracy = [
    float(plain["test_accuracy"]),
    float(residual["test_accuracy"])
]

plt.figure(figsize=(8, 5))

bars = plt.bar(models, test_accuracy)

plt.title("Plain CNN vs Residual CNN - Test Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for bar, value in zip(bars, test_accuracy):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "cnn_accuracy_comparison.png")

plt.show()


# ================================================
# GRAPH 2: TEST LOSS COMPARISON
# ================================================

test_loss = [
    float(plain["test_loss"]),
    float(residual["test_loss"])
]

plt.figure(figsize=(8, 5))

bars = plt.bar(models, test_loss)

plt.title("Plain CNN vs Residual CNN - Test Loss")
plt.ylabel("Test Loss")

for bar, value in zip(bars, test_loss):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.01,
        f"{value:.4f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "cnn_loss_comparison.png")

plt.show()


# ================================================
# GRAPH 3: MOBILENETV2 COMPARISON
# ================================================

methods = [
    "Frozen Feature Extraction",
    "Partial Fine-Tuning"
]

transfer_accuracy = [
    float(frozen["test_accuracy"]),
    float(partial["test_accuracy"])
]

plt.figure(figsize=(9, 5))

bars = plt.bar(methods, transfer_accuracy)

plt.title("MobileNetV2 Transfer Learning Comparison")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)

plt.xticks(rotation=10)

for bar, value in zip(bars, transfer_accuracy):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "mobilenet_comparison.png")

plt.show()


print("\nAll comparison graphs saved successfully!")
