"""Extract one frame per second from a video, starting with frame zero."""

import argparse
import math
from pathlib import Path

import cv2


def extract_frames(video, output):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video or frame rate: {video}")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        index = count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= round(count * fps):
                path = output / f"frame{index}.jpg"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"Could not write {path}")
                count += 1
            index += 1
        if not count:
            raise ValueError(f"No frames decoded from {video}")
        return count
    finally:
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/frames"))
    args = parser.parse_args()
    print(f"Extracted {extract_frames(args.video, args.output)} frames")
