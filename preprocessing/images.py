"""Resize an image directory or inspect the input tensor of a single image."""

import argparse
from pathlib import Path

from PIL import Image


def resize_images(source_folder, destination_folder, size=(224, 224)):
    source = Path(source_folder)
    destination = Path(destination_folder)
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate output directory to preserve original images")
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            with Image.open(path) as image:
                image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
                    destination / path.name
                )


def image_to_tensor(image_path):
    from torchvision.transforms.functional import to_tensor

    with Image.open(image_path) as image:
        resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        return to_tensor(resized).unsqueeze(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/resized"))
    parser.add_argument("--size", nargs=2, type=int, default=(224, 224), metavar=("W", "H"))
    args = parser.parse_args()
    if args.source.is_dir():
        resize_images(args.source, args.output, tuple(args.size))
    else:
        print(image_to_tensor(args.source).shape)
