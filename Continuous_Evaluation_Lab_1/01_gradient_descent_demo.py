"""Demonstrate batch, stochastic, and mini-batch gradient descent.

This program uses a small synthetic regression dataset so that the three
update strategies can be compared without downloading a dataset.
"""

from pathlib import Path
import csv
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------
# 1. Reproducibility and output folder
# ---------------------------------------------------------------------
SEED = 42
EPOCHS = 120
LEARNING_RATE = 0.05
MINI_BATCH_SIZE = 32

random.seed(SEED)
torch.manual_seed(SEED)

PROGRAM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROGRAM_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# 2. Create a small regression dataset: y = 3x + 2 + noise
# ---------------------------------------------------------------------
generator = torch.Generator().manual_seed(SEED)
x = torch.linspace(-1.0, 1.0, steps=256).unsqueeze(1)
noise = 0.15 * torch.randn(256, 1, generator=generator)
y = 3.0 * x + 2.0 + noise

dataset = TensorDataset(x, y)
full_x, full_y = x, y

# Use the same starting weights for all three experiments.
initial_model = nn.Linear(1, 1)
initial_state = {
    key: value.detach().clone()
    for key, value in initial_model.state_dict().items()
}


# ---------------------------------------------------------------------
# 3. Train with the selected batch strategy
# ---------------------------------------------------------------------
strategies = {
    "Batch GD": len(dataset),
    "Stochastic GD": 1,
    "Mini-batch GD (32)": MINI_BATCH_SIZE,
}

all_history = []
summary_rows = []

for strategy_name, batch_size in strategies.items():
    model = nn.Linear(1, 1)
    model.load_state_dict(initial_state)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    loss_function = nn.MSELoss()

    loader_generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_update_count = 0

        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_x)
            loss = loss_function(predictions, batch_y)
            loss.backward()
            optimizer.step()
            epoch_update_count += 1

        # Evaluate on the complete dataset, not one random mini-batch.
        model.eval()
        with torch.no_grad():
            full_loss = loss_function(model(full_x), full_y).item()

        row = {
            "strategy": strategy_name,
            "epoch": epoch,
            "dataset_size": len(dataset),
            "batch_size": batch_size,
            "updates_this_epoch": epoch_update_count,
            "full_dataset_mse": full_loss,
        }
        all_history.append(row)

    learned_weight = model.weight.item()
    learned_bias = model.bias.item()
    final_loss = all_history[-1]["full_dataset_mse"]

    summary_rows.append({
        "strategy": strategy_name,
        "batch_size": batch_size,
        "updates_per_epoch": len(loader),
        "final_mse": final_loss,
        "learned_weight": learned_weight,
        "learned_bias": learned_bias,
    })

    print(
        f"{strategy_name:20s} | batch_size={batch_size:3d} | "
        f"final MSE={final_loss:.5f} | "
        f"learned y={learned_weight:.3f}x + {learned_bias:.3f}"
    )


# ---------------------------------------------------------------------
# 4. Save results to CSV
# ---------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


write_csv(OUTPUT_DIR / "gradient_descent_history.csv", all_history)
write_csv(OUTPUT_DIR / "gradient_descent_summary.csv", summary_rows)


# ---------------------------------------------------------------------
# 5. Plot loss curves
# ---------------------------------------------------------------------
plt.figure(figsize=(9, 5))
for strategy_name in strategies:
    rows = [row for row in all_history if row["strategy"] == strategy_name]
    plt.plot(
        [row["epoch"] for row in rows],
        [row["full_dataset_mse"] for row in rows],
        marker="o",
        markersize=3,
        label=strategy_name,
    )

plt.title("Batch, Stochastic and Mini-batch Gradient Descent")
plt.xlabel("Epoch")
plt.ylabel("Full-dataset Mean Squared Error")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "gradient_descent_loss.png", dpi=200)
plt.show()

print("\nGradient-descent demonstration completed.")
print(f"Results saved in: {OUTPUT_DIR}")
