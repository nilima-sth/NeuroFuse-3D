#!/usr/bin/env python3
"""Generate a clearly labelled synthetic tone/silence WAV for workflow checks."""

import argparse
import wave
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing file")
    if args.output.suffix.lower() != ".wav":
        parser.error("Choose a .wav output file")
    rate = 16000
    time = np.arange(rate * 8) / rate
    samples = .1 * np.sin(2 * np.pi * 180 * time)
    samples[rate:rate * 3 // 2] = 0
    samples[rate * 4:rate * 5] = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        with wave.open(handle, "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes((samples * 32767).astype("<i2").tobytes())
    print(f"Synthetic tone/silence only, not human speech: {args.output.resolve()}")


if __name__ == "__main__":
    main()
