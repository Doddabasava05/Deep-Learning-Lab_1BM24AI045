"""Vanilla RNN classifier implemented from scratch with NumPy.

Features:
- Manual forward pass and backpropagation through time (BPTT).
- Central finite-difference numerical gradient verification.
- Variable-length MFCC sequences using sequence lengths (padding is masked).
- Adam optimizer, gradient clipping, validation-based early stopping.
- Hidden-state evolution, training curves, and test confusion matrix.

Expected data file (created by 01_prepare_mfcc.py):
    X_train: float array [N_train, T_train, n_mfcc]
    y_train: integer labels [N_train] in 0..9
    lengths_train: valid frame counts [N_train]
    X_test, y_test, lengths_test: analogous test arrays
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class VanillaRNN:
    """Many-to-one tanh RNN with a softmax classification output."""

    PARAMETER_NAMES = ("Wxh", "Whh", "bh", "Why", "by")

    def __init__(self, input_size: int, hidden_size: int, num_classes: int, seed: int = 42,
                 dtype: type = np.float32):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.dtype = dtype
        rng = np.random.default_rng(seed)

        # Variance-scaled initialization for a tanh RNN.
        self.params = {
            "Wxh": (rng.standard_normal((hidden_size, input_size)) * np.sqrt(1.0 / input_size)).astype(dtype),
            "Whh": (rng.standard_normal((hidden_size, hidden_size)) * np.sqrt(1.0 / hidden_size)).astype(dtype),
            "bh": np.zeros(hidden_size, dtype=dtype),
            "Why": (rng.standard_normal((num_classes, hidden_size)) * np.sqrt(1.0 / hidden_size)).astype(dtype),
            "by": np.zeros(num_classes, dtype=dtype),
        }

    def forward(self, x: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return logits and cache. x has shape [batch, time, features]."""
        x = np.asarray(x, dtype=self.dtype)
        lengths = np.asarray(lengths, dtype=np.int64)
        if x.ndim != 3:
            raise ValueError(f"Expected x with 3 dimensions [B,T,F], received {x.shape}")
        batch_size, time_steps, feature_dim = x.shape
        if feature_dim != self.input_size:
            raise ValueError(f"Expected {self.input_size} MFCC features, received {feature_dim}")
        if lengths.shape != (batch_size,) or np.any(lengths < 1) or np.any(lengths > time_steps):
            raise ValueError("Each sequence length must be between 1 and the padded time dimension.")

        h_states = np.zeros((batch_size, time_steps, self.hidden_size), dtype=self.dtype)
        h_previous = np.zeros_like(h_states)
        h_t = np.zeros((batch_size, self.hidden_size), dtype=self.dtype)

        wxh, whh, bh = self.params["Wxh"], self.params["Whh"], self.params["bh"]
        for t in range(time_steps):
            h_previous[:, t, :] = h_t
            candidate = np.tanh(x[:, t, :] @ wxh.T + h_t @ whh.T + bh)
            active = (lengths > t)[:, None]
            # For padded steps, carry the previous hidden state unchanged.
            h_t = np.where(active, candidate, h_t)
            h_states[:, t, :] = h_t

        final_h = h_states[np.arange(batch_size), lengths - 1]
        logits = final_h @ self.params["Why"].T + self.params["by"]
        cache = {
            "x": x,
            "lengths": lengths,
            "h_states": h_states,
            "h_previous": h_previous,
            "final_h": final_h,
        }
        return logits, cache

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def loss_and_gradients(self, x: np.ndarray, lengths: np.ndarray,
                           labels: np.ndarray) -> tuple[float, dict[str, np.ndarray], np.ndarray, dict]:
        labels = np.asarray(labels, dtype=np.int64)
        logits, cache = self.forward(x, lengths)
        probs = self.softmax(logits)
        batch_size = labels.shape[0]
        if labels.shape != (batch_size,) or np.any(labels < 0) or np.any(labels >= self.num_classes):
            raise ValueError("Labels must be a 1-D array containing valid class indices.")

        eps = 1e-12
        loss = -np.log(np.maximum(probs[np.arange(batch_size), labels], eps)).mean()

        dlogits = probs.copy()
        dlogits[np.arange(batch_size), labels] -= 1.0
        dlogits /= batch_size

        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        grads["Why"] = dlogits.T @ cache["final_h"]
        grads["by"] = dlogits.sum(axis=0)
        dh_final = dlogits @ self.params["Why"]

        x_batch = cache["x"]
        lengths_arr = cache["lengths"]
        h_states = cache["h_states"]
        h_previous = cache["h_previous"]
        time_steps = x_batch.shape[1]

        # Inject the classifier gradient at each sample's final valid timestep.
        direct_hidden_grad = np.zeros_like(h_states)
        direct_hidden_grad[np.arange(batch_size), lengths_arr - 1, :] = dh_final
        dh_next = np.zeros((batch_size, self.hidden_size), dtype=self.dtype)

        for t in range(time_steps - 1, -1, -1):
            active = (lengths_arr > t)[:, None]
            dh_total = direct_hidden_grad[:, t, :] + dh_next
            dh_pre = dh_total * (1.0 - h_states[:, t, :] ** 2)
            dh_pre = np.where(active, dh_pre, 0.0)

            grads["Wxh"] += dh_pre.T @ x_batch[:, t, :]
            grads["Whh"] += dh_pre.T @ h_previous[:, t, :]
            grads["bh"] += dh_pre.sum(axis=0)

            # Active timestep: gradient passes through tanh/recurrent matrix.
            # Padded timestep: h_t == h_(t-1), so gradient passes through identity.
            dh_next = dh_pre @ self.params["Whh"] + np.where(active, 0.0, dh_total)

        return float(loss), grads, probs, cache

    def predict(self, x: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(x, lengths)
        return np.argmax(logits, axis=1)


def numerical_gradient_check() -> float:
    """Compare analytical BPTT gradients with central finite differences."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 4, 3)).astype(np.float64)
    lengths = np.asarray([4, 2], dtype=np.int64)
    labels = np.asarray([1, 2], dtype=np.int64)
    model = VanillaRNN(input_size=3, hidden_size=4, num_classes=3, seed=11, dtype=np.float64)
    _loss, analytic, _probs, _cache = model.loss_and_gradients(x, lengths, labels)

    epsilon = 1e-5
    max_abs_error = 0.0
    max_rel_error = 0.0
    checked = 0
    for name in model.PARAMETER_NAMES:
        parameter = model.params[name]
        numerical = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus_loss = model.loss_and_gradients(x, lengths, labels)[0]
            parameter[index] = original - epsilon
            minus_loss = model.loss_and_gradients(x, lengths, labels)[0]
            parameter[index] = original
            numerical[index] = (plus_loss - minus_loss) / (2.0 * epsilon)
        abs_error = np.max(np.abs(analytic[name] - numerical))
        denom = np.maximum(1e-8, np.abs(analytic[name]) + np.abs(numerical))
        rel_error = np.max(np.abs(analytic[name] - numerical) / denom)
        max_abs_error = max(max_abs_error, float(abs_error))
        max_rel_error = max(max_rel_error, float(rel_error))
        checked += parameter.size
        print(f"{name:>4s}: max absolute error={abs_error:.3e}, max relative error={rel_error:.3e}")

    print(f"Checked {checked} scalar parameters across all RNN weights and biases.")
    print(f"Overall maximum absolute error: {max_abs_error:.3e}")
    print(f"Overall maximum relative error: {max_rel_error:.3e}")
    if max_abs_error > 2e-5:
        raise RuntimeError("Numerical gradient check failed; inspect the BPTT implementation.")
    print("Numerical gradient verification PASSED.")
    return max_abs_error


def stratified_train_validation_split(y: np.ndarray, validation_fraction: float = 0.15,
                                      seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        n_val = max(1, int(round(len(indices) * validation_fraction)))
        validation_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices), np.asarray(validation_indices)


def fit_feature_normalization(x_train: np.ndarray, lengths_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_frames = [x_train[i, : int(lengths_train[i])] for i in range(len(x_train))]
    all_frames = np.concatenate(valid_frames, axis=0).astype(np.float64)
    mean = all_frames.mean(axis=0).astype(np.float32)
    std = all_frames.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def normalize_sequences(x: np.ndarray, lengths: np.ndarray, mean: np.ndarray,
                        std: np.ndarray) -> np.ndarray:
    result = np.zeros_like(x, dtype=np.float32)
    for i, length in enumerate(lengths):
        length_int = int(length)
        result[i, :length_int] = (x[i, :length_int] - mean) / std
    return result


def softmax_cross_entropy_metrics(model: VanillaRNN, x: np.ndarray,
                                  lengths: np.ndarray, y: np.ndarray,
                                  batch_size: int = 128) -> tuple[float, float, np.ndarray]:
    total_loss = 0.0
    all_predictions: list[np.ndarray] = []
    for start in range(0, len(y), batch_size):
        end = min(start + batch_size, len(y))
        loss, _grads, probs, _cache = model.loss_and_gradients(
            x[start:end], lengths[start:end], y[start:end]
        )
        total_loss += loss * (end - start)
        all_predictions.append(np.argmax(probs, axis=1))
    predictions = np.concatenate(all_predictions)
    accuracy = float(np.mean(predictions == y))
    return total_loss / len(y), accuracy, predictions


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores))


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          num_classes: int, output_path: Path) -> None:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for actual, predicted in zip(y_true, y_pred):
        matrix[int(actual), int(predicted)] += 1
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of recordings")
    ax.set_title("NumPy RNN — Spoken Digit Confusion Matrix")
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("Actual digit")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_hidden_state_plot(model: VanillaRNN, x_one: np.ndarray,
                           length: int, output_path: Path) -> None:
    x_batch = x_one[None, :, :]
    lengths = np.asarray([length], dtype=np.int64)
    _logits, cache = model.forward(x_batch, lengths)
    states = cache["h_states"][0, :length, :]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    heatmap = axes[0].imshow(states.T, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_title("Hidden-State Evolution Across MFCC Frames")
    axes[0].set_xlabel("MFCC time frame")
    axes[0].set_ylabel("Hidden unit")
    fig.colorbar(heatmap, ax=axes[0], label="Hidden activation")

    n_units = min(6, states.shape[1])
    for unit in range(n_units):
        axes[1].plot(np.arange(length), states[:, unit], label=f"Hidden unit {unit + 1}")
    axes[1].set_title("Selected Hidden Units Over Time")
    axes[1].set_xlabel("MFCC time frame")
    axes[1].set_ylabel("Activation")
    axes[1].legend(ncol=3, fontsize=8)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_training_curves(history: list[dict], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label="Validation")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], marker="o", label="Train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], marker="o", label="Validation")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def train_model(model: VanillaRNN, x_train: np.ndarray, y_train: np.ndarray,
                lengths_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                lengths_val: np.ndarray, output_dir: Path, epochs: int,
                batch_size: int, learning_rate: float, patience: int,
                seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    first_moment = {name: np.zeros_like(value) for name, value in model.params.items()}
    second_moment = {name: np.zeros_like(value) for name, value in model.params.items()}
    step = 0
    best_val_loss = float("inf")
    best_params = {name: value.copy() for name, value in model.params.items()}
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        permutation = rng.permutation(len(y_train))
        weighted_loss = 0.0
        correct = 0
        total = 0

        for start in range(0, len(permutation), batch_size):
            batch_indices = permutation[start:start + batch_size]
            xb = x_train[batch_indices]
            yb = y_train[batch_indices]
            lb = lengths_train[batch_indices]

            loss, grads, probs, _cache = model.loss_and_gradients(xb, lb, yb)
            grad_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            if grad_norm > 5.0:
                scale = 5.0 / (grad_norm + 1e-12)
                grads = {name: grad * scale for name, grad in grads.items()}

            step += 1
            for name in model.PARAMETER_NAMES:
                grad = grads[name]
                first_moment[name] = beta1 * first_moment[name] + (1.0 - beta1) * grad
                second_moment[name] = beta2 * second_moment[name] + (1.0 - beta2) * (grad * grad)
                m_hat = first_moment[name] / (1.0 - beta1 ** step)
                v_hat = second_moment[name] / (1.0 - beta2 ** step)
                model.params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + adam_eps)

            predictions = np.argmax(probs, axis=1)
            weighted_loss += loss * len(batch_indices)
            correct += int(np.sum(predictions == yb))
            total += len(batch_indices)

        train_loss = weighted_loss / total
        train_accuracy = correct / total
        val_loss, val_accuracy, _ = softmax_cross_entropy_metrics(
            model, x_val, lengths_val, y_val
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(row)
        print(
            f"Epoch [{epoch:02d}/{epochs}] "
            f"Train loss: {train_loss:.4f} | Train acc: {train_accuracy * 100:.2f}% | "
            f"Val loss: {val_loss:.4f} | Val acc: {val_accuracy * 100:.2f}%"
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_params = {name: value.copy() for name, value in model.params.items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: validation loss did not improve for {patience} epochs.")
                break

    model.params = best_params
    save_training_curves(history, output_dir / "training_curves.png")
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    return history


def load_mfcc_data(path: Path) -> tuple[np.ndarray, ...]:
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared MFCC file not found: {path}\n"
            "Run 01_prepare_mfcc.py first, or provide --data with an NPZ containing "
            "X_train, y_train, lengths_train, X_test, y_test, lengths_test."
        )
    with np.load(path, allow_pickle=False) as data:
        required = {"X_train", "y_train", "X_test", "y_test"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"MFCC NPZ is missing required arrays: {sorted(missing)}")
        x_train = np.asarray(data["X_train"], dtype=np.float32)
        y_train = np.asarray(data["y_train"], dtype=np.int64)
        x_test = np.asarray(data["X_test"], dtype=np.float32)
        y_test = np.asarray(data["y_test"], dtype=np.int64)
        lengths_train = (
            np.asarray(data["lengths_train"], dtype=np.int64)
            if "lengths_train" in data.files else np.full(len(y_train), x_train.shape[1], dtype=np.int64)
        )
        lengths_test = (
            np.asarray(data["lengths_test"], dtype=np.int64)
            if "lengths_test" in data.files else np.full(len(y_test), x_test.shape[1], dtype=np.int64)
        )

    if x_train.ndim != 3 or x_test.ndim != 3:
        raise ValueError("X_train and X_test must have shape [samples, time, MFCC_features].")
    if x_train.shape[2] != x_test.shape[2]:
        raise ValueError("Train and test MFCC feature dimensions do not match.")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Number of sequences and labels do not match.")
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("MFCC arrays contain NaN or infinite values.")
    return x_train, y_train, lengths_train, x_test, y_test, lengths_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a NumPy vanilla RNN on MFCC spoken-digit sequences.")
    parser.add_argument(
        "--data", type=Path,
        default=Path(__file__).resolve().parent / "data" / "mfcc_spoken_digits.npz",
        help="Prepared MFCC NPZ file.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad-check-only", action="store_true", help="Run BPTT numerical verification and exit.")
    args = parser.parse_args()

    print("=" * 58)
    print("PROGRAM 5 — NUMPY RNN, BPTT AND SPOKEN-DIGIT CLASSIFICATION")
    print("=" * 58)
    print("\n1. Numerical gradient verification")
    numerical_gradient_check()
    if args.grad_check_only:
        return

    print("\n2. Loading prepared MFCC sequences")
    x_train_all, y_train_all, lengths_train_all, x_test, y_test, lengths_test = load_mfcc_data(args.data)
    print(f"Training sequences: {len(y_train_all)} | padded shape: {x_train_all.shape}")
    print(f"Testing sequences:  {len(y_test)} | padded shape: {x_test.shape}")
    print(f"MFCC features:      {x_train_all.shape[2]}")
    print(f"Classes:            {len(np.unique(np.concatenate([y_train_all, y_test])))}")

    # Create a stratified validation split from the official training set only.
    train_indices, val_indices = stratified_train_validation_split(y_train_all, seed=args.seed)
    x_train_raw, y_train, lengths_train = (
        x_train_all[train_indices], y_train_all[train_indices], lengths_train_all[train_indices]
    )
    x_val_raw, y_val, lengths_val = (
        x_train_all[val_indices], y_train_all[val_indices], lengths_train_all[val_indices]
    )

    # Fit feature normalization on training frames only (no validation/test leakage).
    mean, std = fit_feature_normalization(x_train_raw, lengths_train)
    x_train = normalize_sequences(x_train_raw, lengths_train, mean, std)
    x_val = normalize_sequences(x_val_raw, lengths_val, mean, std)
    x_test_norm = normalize_sequences(x_test, lengths_test, mean, std)

    num_classes = int(max(y_train_all.max(), y_test.max())) + 1
    model = VanillaRNN(
        input_size=x_train.shape[2],
        hidden_size=args.hidden_size,
        num_classes=num_classes,
        seed=args.seed,
    )

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n3. Training NumPy RNN with BPTT + Adam")
    history = train_model(
        model=model,
        x_train=x_train,
        y_train=y_train,
        lengths_train=lengths_train,
        x_val=x_val,
        y_val=y_val,
        lengths_val=lengths_val,
        output_dir=output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
    )

    print("\n4. Final test evaluation")
    test_loss, test_accuracy, test_predictions = softmax_cross_entropy_metrics(
        model, x_test_norm, lengths_test, y_test
    )
    test_macro_f1 = macro_f1_score(y_test, test_predictions, num_classes)
    print(f"Test loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test macro-F1: {test_macro_f1:.4f}")

    model_path = output_dir / "numpy_vanilla_rnn_spoken_digits.npz"
    np.savez_compressed(
        model_path,
        **model.params,
        feature_mean=mean,
        feature_std=std,
        input_size=np.asarray(model.input_size),
        hidden_size=np.asarray(model.hidden_size),
        num_classes=np.asarray(model.num_classes),
    )

    metrics_path = output_dir / "test_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["test_loss", "test_accuracy", "test_macro_f1"])
        writer.writeheader()
        writer.writerow({
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_macro_f1": test_macro_f1,
        })

    save_confusion_matrix(y_test, test_predictions, num_classes, output_dir / "confusion_matrix.png")
    save_hidden_state_plot(
        model,
        x_test_norm[0],
        int(lengths_test[0]),
        output_dir / "hidden_state_evolution.png",
    )

    print("\nSaved outputs:")
    for filename in (
        "numpy_vanilla_rnn_spoken_digits.npz",
        "training_history.csv",
        "test_metrics.csv",
        "training_curves.png",
        "hidden_state_evolution.png",
        "confusion_matrix.png",
    ):
        print(f"  - {output_dir / filename}")
    print("\nProgram 5 completed.")


if __name__ == "__main__":
    main()
