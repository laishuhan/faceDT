"""Save MFCC matrices for consecutive one-second audio segments."""

import argparse
from pathlib import Path

import librosa
import numpy as np


def extract_mfcc(audio_file):
    signal, rate = librosa.load(audio_file, sr=None, mono=True)
    if not len(signal):
        raise ValueError("Empty audio file")
    for start in range(0, len(signal), rate):
        segment = signal[start:start + rate]
        if len(segment) < rate:
            segment = np.pad(segment, (0, rate - len(segment)))
        yield librosa.feature.mfcc(y=segment, sr=rate, n_mfcc=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/mfcc.npy"))
    args = parser.parse_args()
    features = np.stack(list(extract_mfcc(args.audio)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, features)
    print(features.shape)
