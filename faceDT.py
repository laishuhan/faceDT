"""Predict class probabilities for an unlabeled feature CSV."""

import argparse
from pathlib import Path

import torch

from models.lstm import LSTMClassifier
from util import read_csv


@torch.no_grad()
def predict(features, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not {"mean", "scale", "state_dict"}.issubset(saved):
        raise ValueError("Missing training statistics. Retrain with LSTMClassifier.py")
    width = saved["mean"].numel()
    if features.shape[1] != width:
        raise ValueError(f"Expected {width} features per row, got {features.shape[1]}")
    model = LSTMClassifier(width)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    x = (torch.from_numpy(features) - saved["mean"]) / saved["scale"]
    return model(x.float().unsqueeze(1)).softmax(dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Feature rows without labels")
    parser.add_argument("--header", action="store_true", help="Skip the CSV header")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/lstm.pth"))
    parser.add_argument("--image", type=Path, help="Preview an image for the first row")
    args = parser.parse_args()
    probabilities = predict(read_csv(args.csv, args.header), args.checkpoint)
    print("row,prediction,p_fake,p_real")
    for index, (fake, real) in enumerate(probabilities.tolist(), 1):
        print(f"{index},{int(real > fake)},{fake:.6f},{real:.6f}")
    if args.image:
        import matplotlib.pyplot as plt

        plt.imshow(plt.imread(args.image))
        plt.axis("off")
        plt.title(f"{args.image.name} | Row 1, P(fake) = {probabilities[0, 0]:.2%}")
        plt.show()


if __name__ == "__main__":
    main()
