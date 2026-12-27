from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


def read_csv(path, header=False, *, labeled=False):
    table = pd.read_csv(path, header=0 if header else None, dtype=np.float32)
    if labeled and table.iloc[:, -1].isna().any():
        raise ValueError("Missing class label")
    values = table.fillna(0).to_numpy()
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected non-empty, finite numeric data")
    return values


def data_load(path, header=False, seed=42):
    rows = read_csv(path, header, labeled=True)
    if len(rows) < 2 or rows.shape[1] < 2:
        raise ValueError("Expected at least two rows with features and a label")
    if not np.isin(rows[:, -1], [0, 1]).all():
        raise ValueError("Expected binary labels in the last column")
    rows = rows[np.random.default_rng(seed).permutation(len(rows))]
    split = int(0.9 * len(rows))
    features, labels = rows[:, :-1], rows[:, -1].astype(np.int64)
    scaler = StandardScaler().fit(features[:split])
    x = torch.from_numpy(scaler.transform(features)).unsqueeze(1)
    y = torch.from_numpy(labels)
    return x[:split], y[:split], x[split:], y[split:], scaler


def plot_results(losses, labels, predictions, directory):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set(xlabel="Epoch", ylabel="Mean training loss")
    fig.savefig(directory / "loss.png")
    plt.close(fig)

    matrix = ConfusionMatrixDisplay.from_predictions(
        labels, predictions, labels=[0, 1], cmap="Blues", colorbar=False
    )
    matrix.figure_.savefig(directory / "confusion.png")
    plt.close(matrix.figure_)

    fig, ax = plt.subplots()
    index = range(len(labels))
    ax.scatter(index, labels, label="True", marker="o", facecolors="none", edgecolors="C0")
    ax.scatter(index, predictions, label="Predicted", marker="x", color="C1")
    ax.set(xlabel="Validation sample", ylabel="Class", yticks=[0, 1])
    ax.legend()
    fig.savefig(directory / "pre.png")
    plt.close(fig)
