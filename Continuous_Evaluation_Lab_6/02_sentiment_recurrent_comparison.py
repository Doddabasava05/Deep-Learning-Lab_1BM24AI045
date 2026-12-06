"""Compare SimpleRNN, LSTM, GRU and a stacked bidirectional GRU on IMDb sentiment.

Padding is handled with pack_padded_sequence so recurrent layers do not update
hidden states over padded tokens.

Examples:
    python Program_6/02_sentiment_recurrent_comparison.py --quick --epochs 2
    python Program_6/02_sentiment_recurrent_comparison.py --epochs 5
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset


PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> List[str]:
    """A lightweight deterministic tokenizer; avoids external NLP downloads."""
    return re.findall(r"[a-z0-9]+|[^\w\s]", str(text).lower())


def build_vocab(texts: Sequence[str], max_vocab: int = 30000, min_freq: int = 2) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, count in counts.most_common(max_vocab - len(vocab)):
        if count >= min_freq:
            vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: Dict[str, int], max_length: int) -> List[int]:
    tokens = tokenize(text)[:max_length]
    encoded = [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens]
    # pack_padded_sequence does not accept zero-length sequences.
    return encoded if encoded else [vocab[UNK_TOKEN]]


class EncodedReviewDataset(Dataset):
    def __init__(self, rows: Sequence[Dict[str, object]], vocab: Dict[str, int], max_length: int):
        self.encoded = [
            (encode_text(str(row["text"]), vocab, max_length), int(row["label"]))
            for row in rows
        ]

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        tokens, label = self.encoded[index]
        return torch.tensor(tokens, dtype=torch.long), label


def collate_reviews(batch: Sequence[Tuple[torch.Tensor, int]]):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


class SentimentRecurrentClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        cell_type: str,
        embedding_dim: int = 96,
        hidden_size: int = 96,
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cell_type = cell_type.lower()
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout)

        recurrent_types = {
            "simplernn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }
        if self.cell_type not in recurrent_types:
            raise ValueError(f"Unsupported recurrent cell: {cell_type}")

        recurrent_cls = recurrent_types[self.cell_type]
        kwargs = {
            "input_size": embedding_dim,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "batch_first": True,
            "bidirectional": bidirectional,
        }
        if num_layers > 1:
            kwargs["dropout"] = dropout
        if self.cell_type == "simplernn":
            kwargs["nonlinearity"] = "tanh"
        self.rnn = recurrent_cls(**kwargs)

        representation_size = hidden_size * self.num_directions
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(representation_size, 2)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(token_ids))

        # Lengths are kept on CPU for pack_padded_sequence. Padding positions
        # are excluded from the recurrent computation, not treated as words.
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, state = self.rnn(packed)
        hidden_state = state[0] if self.cell_type == "lstm" else state

        # Shape: [num_layers * num_directions, batch, hidden_size].
        hidden_state = hidden_state.view(
            self.num_layers,
            self.num_directions,
            token_ids.size(0),
            self.hidden_size,
        )
        last_layer = hidden_state[-1]
        if self.num_directions == 2:
            final_representation = torch.cat((last_layer[0], last_layer[1]), dim=1)
        else:
            final_representation = last_layer[0]

        return self.classifier(self.output_dropout(final_representation))


def subset_rows(dataset, n: int, seed: int) -> List[Dict[str, object]]:
    shuffled = dataset.shuffle(seed=seed)
    chosen = shuffled.select(range(min(n, len(shuffled))))
    return [{"text": row["text"], "label": row["label"]} for row in chosen]


def load_imdb_data(quick: bool):
    print("Loading IMDb sentiment dataset from Hugging Face Hub...")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing Hugging Face Datasets. Install it with: python -m pip install datasets") from exc
    raw = load_dataset("stanfordnlp/imdb")
    split = raw["train"].train_test_split(test_size=0.1, seed=42)

    if quick:
        train_rows = subset_rows(split["train"], 1800, seed=101)
        val_rows = subset_rows(split["test"], 500, seed=102)
        test_rows = subset_rows(raw["test"], 1000, seed=103)
        max_length = 160
    else:
        train_rows = [{"text": row["text"], "label": row["label"]} for row in split["train"]]
        val_rows = [{"text": row["text"], "label": row["label"]} for row in split["test"]]
        test_rows = [{"text": row["text"], "label": row["label"]} for row in raw["test"]]
        max_length = 256

    return train_rows, val_rows, test_rows, max_length


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_labels: List[int] = []
    all_predictions: List[int] = []
    total_loss = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for token_ids, lengths, labels in loader:
            token_ids = token_ids.to(device)
            labels = labels.to(device)
            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())

    accuracy = accuracy_score(all_labels, all_predictions) if all_labels else 0.0
    macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0) if all_labels else 0.0
    return total_loss / max(total, 1), accuracy, macro_f1, all_labels, all_predictions


def train_and_evaluate_model(
    model_name: str,
    model_kwargs: Dict[str, object],
    vocab_size: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
    output_dir: Path,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    set_seed(123)
    model = SentimentRecurrentClassifier(vocab_size=vocab_size, **model_kwargs).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    history: List[Dict[str, object]] = []
    total_training_seconds = 0.0

    for epoch in range(epochs):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_start = time.perf_counter()
        train_loss_sum = 0.0
        train_total = 0
        train_correct = 0
        gradient_norms: List[float] = []

        for token_ids, lengths, labels in train_loader:
            token_ids = token_ids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            gradient_norms.append(float(grad_norm.item()))
            optimizer.step()

            train_loss_sum += loss.item() * labels.size(0)
            train_total += labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start
        total_training_seconds += epoch_seconds
        train_loss = train_loss_sum / max(train_total, 1)
        train_accuracy = train_correct / max(train_total, 1)
        val_loss, val_accuracy, val_f1, _, _ = evaluate(model, val_loader, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1

        record = {
            "model": model_name,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "validation_macro_f1": val_f1,
            "epoch_training_seconds": epoch_seconds,
            "mean_gradient_norm_before_clipping": float(np.mean(gradient_norms)) if gradient_norms else 0.0,
        }
        history.append(record)
        print(
            f"{model_name:16s} | Epoch {epoch + 1:02d}/{epochs} "
            f"| train acc {100 * train_accuracy:6.2f}% "
            f"| val acc {100 * val_accuracy:6.2f}% "
            f"| epoch time {epoch_seconds:.1f}s"
        )

    model.load_state_dict(best_state)
    test_loss, test_accuracy, test_f1, test_labels, test_predictions = evaluate(model, test_loader, device)
    torch.save(best_state, output_dir / f"{model_name.lower()}_best.pth")

    report = classification_report(
        test_labels,
        test_predictions,
        target_names=["negative", "positive"],
        digits=4,
        zero_division=0,
    )
    (output_dir / f"{model_name.lower()}_classification_report.txt").write_text(report, encoding="utf-8")

    summary: Dict[str, object] = {
        "model": model_name,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_f1,
        "parameter_count": parameter_count,
        "training_time_seconds": total_training_seconds,
        "best_validation_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "epochs_run": epochs,
    }

    # Save per-model training curve.
    epochs_axis = [int(row["epoch"]) for row in history]
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs_axis, [float(row["train_loss"]) for row in history], label="Training loss")
    plt.plot(epochs_axis, [float(row["validation_loss"]) for row in history], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name}: training and validation loss")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / f"{model_name.lower()}_loss_curve.png", dpi=180)
    plt.close()

    return summary, history


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use small splits to check the pipeline")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-vocab", type=int, default=30000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_rows, val_rows, test_rows, max_length = load_imdb_data(args.quick)
    vocab = build_vocab([row["text"] for row in train_rows], args.max_vocab, args.min_frequency)
    print(f"Dataset sizes | train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    print(f"Vocabulary size: {len(vocab)} | max sequence length: {max_length}")

    # Store vocabulary for reproducibility/inference.
    import json
    (OUTPUT_DIR / "imdb_vocabulary.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    train_dataset = EncodedReviewDataset(train_rows, vocab, max_length)
    val_dataset = EncodedReviewDataset(val_rows, vocab, max_length)
    test_dataset = EncodedReviewDataset(test_rows, vocab, max_length)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "collate_fn": collate_reviews,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    epochs = args.epochs or (2 if args.quick else 5)
    experiments = [
        ("SimpleRNN", {"cell_type": "simplernn", "num_layers": 1, "bidirectional": False}),
        ("LSTM", {"cell_type": "lstm", "num_layers": 1, "bidirectional": False}),
        ("GRU", {"cell_type": "gru", "num_layers": 1, "bidirectional": False}),
        ("BiGRU_2Layer", {"cell_type": "gru", "num_layers": 2, "bidirectional": True}),
    ]

    summaries: List[Dict[str, object]] = []
    all_history: List[Dict[str, object]] = []
    for model_name, kwargs in experiments:
        print(f"\nTraining {model_name}...")
        summary, history = train_and_evaluate_model(
            model_name,
            kwargs,
            len(vocab),
            train_loader,
            val_loader,
            test_loader,
            epochs,
            device,
            OUTPUT_DIR,
        )
        summaries.append(summary)
        all_history.extend(history)
        print(
            f"{model_name} test accuracy={100 * float(summary['test_accuracy']):.2f}% "
            f"macro-F1={float(summary['test_macro_f1']):.4f} "
            f"parameters={summary['parameter_count']:,} "
            f"training time={float(summary['training_time_seconds']):.1f}s"
        )

    write_csv(OUTPUT_DIR / "sentiment_model_comparison.csv", summaries)
    write_csv(OUTPUT_DIR / "sentiment_training_history.csv", all_history)

    names = [str(row["model"]) for row in summaries]
    metrics = [
        ("test_accuracy", "Test accuracy", "sentiment_test_accuracy.png"),
        ("parameter_count", "Trainable parameters", "sentiment_parameter_count.png"),
        ("training_time_seconds", "Training time (seconds)", "sentiment_training_time.png"),
    ]
    for key, ylabel, filename in metrics:
        values = [float(row[key]) for row in summaries]
        plt.figure(figsize=(9, 5))
        bars = plt.bar(names, values)
        plt.ylabel(ylabel)
        plt.title(f"Recurrent sentiment models: {ylabel}")
        plt.xticks(rotation=12)
        for bar, value in zip(bars, values):
            label = f"{value:.2f}" if key != "parameter_count" else f"{int(value):,}"
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label, ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=180)
        plt.close()

    print("\nSentiment model comparison completed.")
    print(f"Results saved in: {OUTPUT_DIR}")
    print("Padding is masked with pack_padded_sequence; all models use the same train/validation/test split.")


if __name__ == "__main__":
    main()
