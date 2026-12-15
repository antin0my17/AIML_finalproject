"""Step 3: train the baseline MLP on 30-frame windows.

Two modes:
    python scripts/p3_train_mlp.py           # train on X_train, validate on X_val (held-out
                                             # pitchers) each epoch, keep the best epoch
                                             # -> checkpoints/best_mlp.pth, results/baseline_history.csv
    python scripts/p3_train_mlp.py --final   # FINAL model: train on every pitcher (train + val,
                                             # flipped clips included) with exactly the setting
                                             # that cross-validation (p5) evaluated: 30 epochs,
                                             # last epoch kept, no early stopping
                                             # -> checkpoints/final_mlp.pth (used by p4)

The final model has no validation set of its own: its expected accuracy on new
pitchers is the leave-one-pitcher-out estimate from p5 (config flip_aug).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def train_final(seed=0):
    """Train on all pitchers (train + val + their flips), keep the last epoch."""
    X = np.concatenate([np.load(DATA_DIR / f"X_{s}.npy") for s in ("train", "val", "val_flip")])
    y = np.concatenate([np.load(DATA_DIR / f"y_{s}.npy") for s in ("train", "val", "val_flip")])
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    config = json.loads((DATA_DIR / "config.json").read_text(encoding="utf-8"))
    print(f"Final model: {len(X)} windows {X.shape[1:]}, per class {np.bincount(y).tolist()}, config {config}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ActionMLP(input_size=X.shape[1] * X.shape[2], num_classes=len(labels))
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(EPOCHS):
        model.train()
        total, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        history.append([epoch + 1, total / n, correct / n])
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss: {total / n:.4f} | Train Acc: {correct / n:.3f}")

    torch.save(model.state_dict(), MODEL_DIR / "final_mlp.pth")
    with open(RESULT_DIR / "final_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc"])
        writer.writerows(history)
    with open(MODEL_DIR / "final_mlp.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
                   "n_windows": int(len(X)), "labels": labels, "preprocessing": config}, f, indent=2)
    print(f"\nSaved {MODEL_DIR / 'final_mlp.pth'}")


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)

    # Create MLP model (input size and class count follow the dataset)
    input_size = X_train.shape[1] * X_train.shape[2]
    model = ActionMLP(input_size=input_size, num_classes=len(labels)).to(device)
    print(f"Input: {X_train.shape[1:]} -> {input_size} features, classes: {len(labels)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    history = []

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    with open(RESULT_DIR / "baseline_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writerows(history)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="train the final model on all pitchers")
    if parser.parse_args().final:
        train_final()
    else:
        main()
