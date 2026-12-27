"""Train the faceDT classifier from a labeled feature CSV."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.lstm import LSTMClassifier
from util import data_load, plot_results


def train_model(model, x, y, num_epochs, batch_size):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    batches = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    losses = []
    model.train()
    for epoch in range(num_epochs):
        total = 0.0
        for inputs, labels in batches:
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        losses.append(total / len(y))
        print(f"Epoch {epoch + 1}/{num_epochs}  loss={losses[-1]:.4f}")
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Features followed by a binary label")
    parser.add_argument("--header", action="store_true", help="Skip the CSV header")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/lstm.pth"))
    parser.add_argument("--plots", type=Path, help="Save validation plots and loss curve")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")

    torch.manual_seed(args.seed)
    x_train, y_train, x_val, y_val, scaler = data_load(args.csv, args.header, args.seed)
    if len(y_train.unique()) < 2:
        parser.error("Training split must contain both classes")
    model = LSTMClassifier(x_train.size(-1))
    losses = train_model(model, x_train, y_train, args.epochs, args.batch_size)
    model.eval()
    with torch.no_grad():
        predicted = model(x_val).argmax(dim=1)
    print(f"Validation accuracy ({len(y_val)} rows): {(predicted == y_val).float().mean():.2%}")

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "mean": torch.from_numpy(scaler.mean_),
        "scale": torch.from_numpy(scaler.scale_),
    }, args.checkpoint)
    print(f"Saved {args.checkpoint}")
    if args.plots:
        plot_results(losses, y_val.numpy(), predicted.numpy(), args.plots)


if __name__ == "__main__":
    main()
