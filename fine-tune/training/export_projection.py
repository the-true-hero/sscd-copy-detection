"""Combine a trained projection with the original SSCD weights."""

import argparse
from pathlib import Path

import torch
from paths import PRETRAINED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = torch.load(PRETRAINED, map_location="cpu", weights_only=True)
    projection = torch.load(args.projection, map_location="cpu", weights_only=True)
    for key in ("weight", "bias"):
        name = f"embeddings.1.{key}"
        if state[name].shape != projection[key].shape:
            raise ValueError(f"Incompatible projection tensor {key}")
        state[name] = projection[key]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)


if __name__ == "__main__":
    main()
