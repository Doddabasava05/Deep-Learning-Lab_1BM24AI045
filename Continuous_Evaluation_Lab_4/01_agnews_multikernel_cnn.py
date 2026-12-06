"""AG News classification with mean pooling, multi-kernel CNN, and gated CNN.

Student-designed extension: gated multi-kernel fusion.
The ablation compares a standard multi-kernel CNN (concatenation of branches)
against the same CNN with a learned soft gate over kernel-size branches.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATASET_ID = "fancyzhx/ag_news"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1
KERNEL_SIZES = (3, 4, 5)

PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Reproducibility is preferred for the lab comparison.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


def build_vocabulary(texts: Sequence[str], max_vocab_size: int) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocabulary = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for token, _ in counter.most_common(max(0, max_vocab_size - len(vocabulary))):
        vocabulary[token] = len(vocabulary)
    return vocabulary


def encode_texts(
    texts: Sequence[str], vocabulary: Dict[str, int], max_length: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode texts to a fixed-length tensor and retain true token lengths."""
    ids = np.full((len(texts), max_length), PAD_IDX, dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)

    for row, text in enumerate(texts):
        tokens = tokenize(text)[:max_length]
        token_ids = [vocabulary.get(token, UNK_IDX) for token in tokens]
        if not token_ids:
            token_ids = [UNK_IDX]
        lengths[row] = len(token_ids)
        ids[row, : len(token_ids)] = token_ids

    return torch.from_numpy(ids), torch.from_numpy(lengths)


def make_tensor_dataset(split, vocabulary: Dict[str, int], max_length: int) -> TensorDataset:
    texts = split["text"]
    labels = torch.tensor([int(label) for label in split["label"]], dtype=torch.long)
    input_ids, lengths = encode_texts(texts, vocabulary, max_length)
    return TensorDataset(input_ids, lengths, labels)


def maybe_limit_split(split, limit: int | None, seed: int):
    if limit is None or len(split) <= limit:
        return split
    # The split has already been shuffled by the stratified split operation.
    return split.select(range(limit))


def load_ag_news(args):
    print(f"Loading AG News from Hugging Face Hub: {DATASET_ID}")
    dataset = load_dataset(DATASET_ID)
    if "train" not in dataset or "test" not in dataset:
        raise RuntimeError("Expected AG News to contain 'train' and 'test' splits.")

    # Create validation data from the training split only. The official test split
    # remains untouched until final evaluation.
    try:
        split = dataset["train"].train_test_split(
            test_size=args.validation_fraction,
            seed=args.seed,
            stratify_by_column="label",
        )
    except (TypeError, ValueError):
        print("Warning: stratified split unavailable; using a seeded random split.")
        split = dataset["train"].train_test_split(
            test_size=args.validation_fraction,
            seed=args.seed,
        )

    train_split = split["train"]
    validation_split = split["test"]
    test_split = dataset["test"]

    if args.quick:
        # Small smoke-test setting for checking the whole pipeline quickly.
        train_limit = min(args.quick_train_samples, len(train_split))
        val_limit = min(args.quick_validation_samples, len(validation_split))
        test_limit = min(args.quick_test_samples, len(test_split))
        train_split = maybe_limit_split(train_split, train_limit, args.seed)
        validation_split = maybe_limit_split(validation_split, val_limit, args.seed)
        test_split = maybe_limit_split(test_split, test_limit, args.seed)

    print(f"Training examples:   {len(train_split):,}")
    print(f"Validation examples: {len(validation_split):,}")
    print(f"Test examples:       {len(test_split):,}")
    return train_split, validation_split, test_split


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
class MeanPooledEmbeddingClassifier(nn.Module):
    """Baseline: mask-aware mean of token embeddings followed by a classifier."""

    def __init__(self, vocab_size: int, embedding_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)  # [batch, length, embedding_dim]
        mask = input_ids.ne(PAD_IDX).unsqueeze(-1).to(embedded.dtype)
        summed = (embedded * mask).sum(dim=1)
        denominator = mask.sum(dim=1).clamp_min(1.0)
        pooled = summed / denominator
        return self.classifier(self.dropout(pooled))


class MultiKernelCNN(nn.Module):
    """Parallel 1D convolutions with different kernel sizes and max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        channels: int,
        num_classes: int,
        dropout: float,
        kernel_sizes: Sequence[int] = KERNEL_SIZES,
    ):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_IDX)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, channels, kernel_size=k) for k in self.kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(self.kernel_sizes), num_classes)

    def extract_branches(self, input_ids: torch.Tensor, lengths: torch.Tensor):
        embedded = self.embedding(input_ids).transpose(1, 2)  # [B, E, L]
        branch_features = []

        for kernel_size, convolution in zip(self.kernel_sizes, self.convolutions):
            feature_map = F.relu(convolution(embedded))  # [B, C, L-k+1]

            # Only pool windows that contain real tokens. For texts shorter than
            # a kernel, retain the first padded window so tensor shapes stay valid.
            valid_windows = (lengths - kernel_size + 1).clamp_min(1)
            positions = torch.arange(feature_map.size(2), device=feature_map.device)
            invalid = positions.unsqueeze(0) >= valid_windows.unsqueeze(1)
            feature_map = feature_map.masked_fill(invalid.unsqueeze(1), -1e4)
            pooled = feature_map.max(dim=2).values
            branch_features.append(pooled)

        return branch_features

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        branches = self.extract_branches(input_ids, lengths)
        combined = torch.cat(branches, dim=1)
        return self.classifier(self.dropout(combined))


class GatedMultiKernelCNN(MultiKernelCNN):
    """Extension: learned soft gates weight the 3-, 4-, and 5-token branches."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.convolutions[0].out_channels
        self.branch_gates = nn.ModuleList([nn.Linear(channels, 1) for _ in self.kernel_sizes])
        self.classifier = nn.Linear(channels, 4)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        branches = self.extract_branches(input_ids, lengths)
        gate_scores = torch.cat(
            [gate(branch) for gate, branch in zip(self.branch_gates, branches)], dim=1
        )  # [B, number_of_kernels]
        gate_weights = torch.softmax(gate_scores, dim=1)
        stacked = torch.stack(branches, dim=1)  # [B, number_of_kernels, channels]
        fused = (stacked * gate_weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(self.dropout(fused))


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    all_targets: List[int] = []
    all_predictions: List[int] = []

    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_examples += batch_size
        all_targets.extend(labels.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": total_correct / max(total_examples, 1),
        "targets": all_targets,
        "predictions": all_predictions,
    }


def save_history_plot(history: List[dict], model_name: str, output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_acc = [row["train_accuracy"] * 100 for row in history]
    val_acc = [row["validation_accuracy"] * 100 for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["validation_loss"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_acc, marker="o", label="Train")
    axes[0].plot(epochs, val_acc, marker="o", label="Validation")
    axes[0].set_title(f"{model_name}: accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, train_loss, marker="o", label="Train")
    axes[1].plot(epochs, val_loss, marker="o", label="Validation")
    axes[1].set_title(f"{model_name}: loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-entropy loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("+", "plus")
    fig.savefig(output_dir / f"{safe_name}_training_curves.png", dpi=180)
    plt.close(fig)


def train_experiment(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    test_loader: DataLoader,
    args,
    device: torch.device,
    label_names: Sequence[str],
):
    print("\n" + "=" * 72)
    print(f"EXPERIMENT: {model_name}")
    print("=" * 72)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {parameter_count:,}")

    best_validation_accuracy = -1.0
    best_state = None
    history: List[dict] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, criterion, device)

        row = {
            "model": model_name,
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
        }
        history.append(row)

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"train loss {row['train_loss']:.4f}, acc {row['train_accuracy'] * 100:.2f}% | "
            f"val loss {row['validation_loss']:.4f}, "
            f"acc {row['validation_accuracy'] * 100:.2f}%"
        )

        if validation_metrics["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = validation_metrics["accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"No checkpoint was produced for {model_name}.")

    model.load_state_dict(best_state)
    model_path = OUTPUT_DIR / f"{model_name.lower().replace(' ', '_').replace('+', 'plus')}.pth"
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "vocab_size": args.vocab_size,
            "embedding_dim": args.embedding_dim,
            "channels": args.channels,
            "max_length": args.max_length,
            "kernel_sizes": list(KERNEL_SIZES),
            "label_names": list(label_names),
            "vocabulary_path": "vocabulary.json",
        },
        model_path,
    )

    test_metrics = run_epoch(model, test_loader, criterion, device)
    test_accuracy = accuracy_score(test_metrics["targets"], test_metrics["predictions"])
    macro_f1 = f1_score(
        test_metrics["targets"], test_metrics["predictions"], average="macro", zero_division=0
    )

    report = classification_report(
        test_metrics["targets"],
        test_metrics["predictions"],
        target_names=list(label_names),
        digits=4,
        zero_division=0,
    )
    report_path = OUTPUT_DIR / f"{model_path.stem}_classification_report.txt"
    report_path.write_text(report, encoding="utf-8")

    elapsed = time.time() - start_time
    summary = {
        "model": model_name,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_accuracy,
        "test_macro_f1": macro_f1,
        "best_validation_accuracy": best_validation_accuracy,
        "trainable_parameters": parameter_count,
        "training_time_seconds": elapsed,
        "checkpoint": model_path.name,
    }

    save_history_plot(history, model_name, OUTPUT_DIR)
    print(f"Best validation accuracy: {best_validation_accuracy * 100:.2f}%")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test macro-F1: {macro_f1:.4f}")
    print(f"Saved model: {model_path.name}")
    print(f"Training time: {elapsed / 60:.1f} minutes")

    return summary, history, test_metrics


def save_comparison_plot(summaries: List[dict]) -> None:
    names = [item["model"] for item in summaries]
    accuracies = [item["test_accuracy"] * 100 for item in summaries]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, accuracies)
    ax.set_title("AG News: test accuracy comparison")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=12)
    for bar, value in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{value:.2f}%", ha="center", va="bottom")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "test_accuracy_comparison.png", dpi=180)
    plt.close(fig)


def save_confusion_matrix(targets: List[int], predictions: List[int], label_names: Sequence[str]) -> None:
    matrix = confusion_matrix(targets, predictions)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Gated Multi-Kernel CNN — Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(label_names)), label_names, rotation=25, ha="right")
    ax.set_yticks(range(len(label_names)), label_names)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gated_cnn_confusion_matrix.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="AG News multi-kernel 1D CNN lab program")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--vocab-size", type=int, default=30000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset to verify the pipeline.")
    parser.add_argument("--quick-train-samples", type=int, default=12000)
    parser.add_argument("--quick-validation-samples", type=int, default=3000)
    parser.add_argument("--quick-test-samples", type=int, default=3000)
    args = parser.parse_args()

    if args.max_length < max(KERNEL_SIZES):
        parser.error(f"--max-length must be at least {max(KERNEL_SIZES)}.")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_split, validation_split, test_split = load_ag_news(args)

    # Vocabulary is built only from training examples to avoid validation/test leakage.
    vocabulary = build_vocabulary(train_split["text"], args.vocab_size)
    actual_vocab_size = len(vocabulary)
    vocabulary_path = OUTPUT_DIR / "vocabulary.json"
    vocabulary_path.write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    print(f"Vocabulary size: {actual_vocab_size:,}")

    train_data = make_tensor_dataset(train_split, vocabulary, args.max_length)
    validation_data = make_tensor_dataset(validation_split, vocabulary, args.max_length)
    test_data = make_tensor_dataset(test_split, vocabulary, args.max_length)

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "pin_memory": device.type == "cuda",
    }
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)
    test_loader = DataLoader(test_data, shuffle=False, **loader_options)

    label_names = LABEL_NAMES
    experiments = [
        (
            "Mean Pooled Baseline",
            MeanPooledEmbeddingClassifier(
                actual_vocab_size, args.embedding_dim, len(label_names), args.dropout
            ),
        ),
        (
            "Multi Kernel CNN",
            MultiKernelCNN(
                actual_vocab_size, args.embedding_dim, args.channels,
                len(label_names), args.dropout
            ),
        ),
        (
            "Gated Multi Kernel CNN",
            GatedMultiKernelCNN(
                actual_vocab_size, args.embedding_dim, args.channels,
                len(label_names), args.dropout
            ),
        ),
    ]

    summaries = []
    histories = []
    gated_test_metrics = None

    for model_name, model in experiments:
        # Re-seed each experiment so that initialization and shuffled minibatches
        # are comparable across models.
        set_seed(args.seed)
        # Reset the sampler generator as well, so each model sees the same
        # minibatch order under the controlled comparison.
        train_loader.generator.manual_seed(args.seed)
        current_summary, history, test_metrics = train_experiment(
            model_name, model, train_loader, validation_loader, test_loader,
            args, device, label_names
        )
        summaries.append(current_summary)
        histories.extend(history)
        if model_name == "Gated Multi Kernel CNN":
            gated_test_metrics = test_metrics

    with (OUTPUT_DIR / "experiment_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    with (OUTPUT_DIR / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(histories[0].keys()))
        writer.writeheader()
        writer.writerows(histories)

    save_comparison_plot(summaries)
    if gated_test_metrics is not None:
        save_confusion_matrix(
            gated_test_metrics["targets"], gated_test_metrics["predictions"], label_names
        )

    print("\n" + "=" * 72)
    print("FINAL ABLATION SUMMARY")
    print("=" * 72)
    for item in summaries:
        print(
            f"{item['model']}: accuracy={item['test_accuracy'] * 100:.2f}%, "
            f"macro-F1={item['test_macro_f1']:.4f}"
        )

    standard_cnn = next(item for item in summaries if item["model"] == "Multi Kernel CNN")
    gated_cnn = next(item for item in summaries if item["model"] == "Gated Multi Kernel CNN")
    difference = (gated_cnn["test_accuracy"] - standard_cnn["test_accuracy"]) * 100
    print(f"\nGating contribution vs standard multi-kernel CNN: {difference:+.2f} percentage points.")
    print("A positive value means the gated extension improved test accuracy in this run.")
    print(f"All outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
