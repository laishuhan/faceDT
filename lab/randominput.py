"""Generate random feature CSVs for testing the training and prediction commands."""

import argparse
from pathlib import Path

import numpy as np


def generate(output, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    train = rng.uniform(-5, 5, size=(1000, 1280))
    labels = np.repeat([0, 1], [900, 100])
    test = rng.uniform(-5, 5, size=(10, 1280))
    np.savetxt(output / "train.csv", np.column_stack((train, labels)), fmt="%.7g", delimiter=",")
    np.savetxt(output / "test.csv", test, fmt="%.7g", delimiter=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.seed)
