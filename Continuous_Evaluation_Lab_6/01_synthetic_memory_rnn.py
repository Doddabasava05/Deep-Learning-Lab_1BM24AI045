"""Compare SimpleRNN, LSTM and GRU on a synthetic delayed-recall task.

Also examines temporal gradient flow, demonstrates gradient clipping, and
runs controlled linear-recurrence probes to illustrate vanishing/exploding
sensitivity when the recurrent multiplier is below/above one.

Examples:
    python Program_6/01_synthetic_memory_rnn.py --quick --epochs 2
    python Program_6/01_synthetic_memory_rnn.py --epochs 12
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_delayed_recall_data(
    n_samples: int, sequence_length: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """First token is the key (class 0..7); later steps contain a fixed delay token (8)."""
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")

    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 8, size=n_samples, dtype=np.int64)
    tokens = np.full((n_samples, sequence_length), 8, dtype=np.int64)
    tokens[:, 0] = labels
    return torch.from_numpy(tokens), torch.from_numpy(labels)


class RecurrentMemoryClassifier(nn.Module):
    def __init__(
        self,
        cell_type: str,
        vocab_size: int = 16,
        embedding_dim: int = 32,
        hidden_size: int = 64,
    ) -> None:
        super().__init__()
        self.cell_type = cell_type.lower()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        if self.cell_type == "simplernn":
            self.rnn = nn.RNN(
                input_size=embedding_dim,
                hidden_size=hidden_size,
                nonlinearity="tanh",
                batch_first=True,
            )
        elif self.cell_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_size,
                batch_first=True,
            )
        elif self.cell_type == "gru":
            self.rnn = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_size,
                batch_first=True,
            )
        else:
            raise ValueError(f"Unknown cell type: {cell_type}")

        # A modest positive forget-gate bias helps the LSTM start with a
        # longer memory horizon on this deliberately delayed-recall task.
        if self.cell_type == "lstm":
            with torch.no_grad():
                for name, parameter in self.rnn.named_parameters():
                    if "bias_ih" in name:
                        parameter[hidden_size : 2 * hidden_size].fill_(1.5)
                    elif "bias_hh" in name:
                        parameter[hidden_size : 2 * hidden_size].zero_()

        self.classifier = nn.Linear(hidden_size, 8)

    def forward(
        self, token_ids: torch.Tensor, capture_embedding_grad: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids)
        if capture_embedding_grad:
            embedded.retain_grad()

        _, state = self.rnn(embedded)
        if self.cell_type == "lstm":
            hidden_state = state[0]
        else:
            hidden_state = state

        final_hidden = hidden_state[-1]
        logits = self.classifier(final_hidden)
        return logits, embedded


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for tokens, labels in loader:
            tokens = tokens.to(device)
            labels = labels.to(device)
            logits, _ = model(tokens)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def temporal_gradient_profile(
    model: RecurrentMemoryClassifier,
    batch: Tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> np.ndarray:
    """Return mean gradient magnitude at each input time step."""
    model.eval()
    model.zero_grad(set_to_none=True)
    tokens, labels = batch
    tokens = tokens.to(device)
    labels = labels.to(device)

    logits, embedded = model(tokens, capture_embedding_grad=True)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()

    if embedded.grad is None:
        raise RuntimeError("Embedding gradients were not retained")
    per_step = embedded.grad.norm(dim=2).mean(dim=0)
    return per_step.detach().cpu().numpy()


def run_linear_stability_probe(sequence_length: int = 60) -> List[Dict[str, float]]:
    """Controlled h_t = scale * h_(t-1) probe; clipping is shown explicitly.

    This is a deliberately simple linear recurrence, not one of the trained
    tanh/GRU/LSTM classifiers. It isolates the effect of recurrent gain.
    """
    results: List[Dict[str, float]] = []
    for scale, label in ((0.5, "vanishing: recurrent gain 0.5"), (1.2, "exploding: recurrent gain 1.2")):
        weight = nn.Parameter(torch.eye(4, dtype=torch.float64) * scale)
        hidden = torch.ones(1, 4, dtype=torch.float64)

        for _ in range(sequence_length):
            hidden = hidden @ weight.T

        loss = hidden.square().mean()
        loss.backward()
        pre_clip_norm = float(weight.grad.norm().item())

        # A 1.0 max-norm threshold changes large gradients but leaves tiny
        # gradients essentially unchanged.
        torch.nn.utils.clip_grad_norm_([weight], max_norm=1.0)
        post_clip_norm = float(weight.grad.norm().item())

        results.append(
            {
                "probe": label,
                "recurrent_gain": scale,
                "sequence_length": sequence_length,
                "final_hidden_abs_mean": float(hidden.abs().mean().item()),
                "loss": float(loss.item()),
                "gradient_norm_before_clipping": pre_clip_norm,
                "gradient_norm_after_clipping": post_clip_norm,
            }
        )
    return results


def train_one_model(
    cell_type: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    diagnostic_batch: Tuple[torch.Tensor, torch.Tensor],
    epochs: int,
    device: torch.device,
    clip_norm: float,
) -> Tuple[Dict[str, float], List[Dict[str, float]], np.ndarray, RecurrentMemoryClassifier]:
    set_seed(123)
    model = RecurrentMemoryClassifier(cell_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()
    history: List[Dict[str, float]] = []
    gradient_norms: List[float] = []
    total_training_seconds = 0.0

    for epoch in range(epochs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_start_time = time.perf_counter()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for tokens, labels in train_loader:
            tokens = tokens.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(tokens)
            loss = criterion(logits, labels)
            loss.backward()

            # clip_grad_norm_ returns the total norm before clipping.
            pre_clip_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=clip_norm
            )
            gradient_norms.append(float(pre_clip_norm.item()))
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_training_seconds = time.perf_counter() - epoch_start_time
        total_training_seconds += epoch_training_seconds

        train_loss = total_loss / max(total, 1)
        train_accuracy = 100.0 * correct / max(total, 1)
        test_loss, test_accuracy = evaluate(model, test_loader, device)
        history.append(
            {
                "model": cell_type,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "mean_gradient_norm_before_clipping": float(np.mean(gradient_norms[-len(train_loader):])),
            }
        )
        print(
            f"{cell_type.upper():9s} | Epoch {epoch + 1:02d}/{epochs} "
            f"| train acc {train_accuracy:6.2f}% "
            f"| test acc {test_accuracy:6.2f}% "
            f"| mean loss {train_loss:.4f}"
        )

    final_test_loss, final_test_accuracy = evaluate(model, test_loader, device)
    profile = temporal_gradient_profile(model, diagnostic_batch, device)

    summary = {
        "model": cell_type,
        "test_loss": final_test_loss,
        "test_accuracy": final_test_accuracy,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "training_time_seconds": total_training_seconds,
        "mean_gradient_norm_before_clipping": float(np.mean(gradient_norms)) if gradient_norms else 0.0,
        "max_gradient_norm_before_clipping": float(np.max(gradient_norms)) if gradient_norms else 0.0,
        "clip_threshold": clip_norm,
    }
    return summary, history, profile, model


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use a smaller dataset for a smoke test")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=15)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.quick:
        n_train, n_test = 1200, 400
        epochs = args.epochs or 2
    else:
        n_train, n_test = 7000, 1500
        epochs = args.epochs or 12

    x_train, y_train = make_delayed_recall_data(n_train, args.sequence_length, seed=1)
    x_test, y_test = make_delayed_recall_data(n_test, args.sequence_length, seed=2)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=256, shuffle=False)
    diagnostic_batch = next(iter(test_loader))

    summaries: List[Dict[str, float]] = []
    all_history: List[Dict[str, float]] = []
    profiles: Dict[str, np.ndarray] = {}

    for cell_type in ("simplernn", "lstm", "gru"):
        print(f"\nTraining {cell_type.upper()} on delayed recall...")
        summary, history, profile, model = train_one_model(
            cell_type,
            train_loader,
            test_loader,
            diagnostic_batch,
            epochs,
            device,
            args.clip_norm,
        )
        summaries.append(summary)
        all_history.extend(history)
        profiles[cell_type] = profile
        torch.save(model.state_dict(), OUTPUT_DIR / f"synthetic_{cell_type}.pth")

    write_csv(OUTPUT_DIR / "synthetic_memory_summary.csv", summaries)
    write_csv(OUTPUT_DIR / "synthetic_memory_history.csv", all_history)

    # Temporal gradient profile: smaller early-time gradients indicate weaker
    # credit assignment to inputs far from the classification step.
    plt.figure(figsize=(9, 5))
    time_steps = np.arange(args.sequence_length)
    for name, values in profiles.items():
        plt.plot(time_steps, values + 1e-20, label=name.upper())
    plt.yscale("log")
    plt.xlabel("Input time step (0 = remembered cue)")
    plt.ylabel("Mean input-gradient L2 norm (log scale)")
    plt.title("Gradient flow through time on delayed-recall task")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "temporal_gradient_flow.png", dpi=200)
    plt.close()

    # Accuracy comparison.
    plt.figure(figsize=(8, 5))
    names = [row["model"].upper() for row in summaries]
    values = [row["test_accuracy"] for row in summaries]
    bars = plt.bar(names, values)
    plt.ylabel("Test accuracy (%)")
    plt.ylim(0, 100)
    plt.title("SimpleRNN vs LSTM vs GRU — delayed recall")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{value:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "synthetic_memory_accuracy.png", dpi=200)
    plt.close()

    stability_rows = run_linear_stability_probe()
    write_csv(OUTPUT_DIR / "vanishing_exploding_probe.csv", stability_rows)
    print("\nControlled recurrent stability probe:")
    for row in stability_rows:
        print(
            f"{row['probe']}: gradient norm before clipping="
            f"{row['gradient_norm_before_clipping']:.4e}, after="
            f"{row['gradient_norm_after_clipping']:.4e}"
        )

    print("\nSynthetic-memory experiment complete.")
    print(f"Results saved in: {OUTPUT_DIR}")
    print("Note: the stability probe is a controlled linear recurrence used to isolate gradient shrinkage/amplification.")


if __name__ == "__main__":
    main()
