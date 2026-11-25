"""Convert Classy SSCD ResNet-50 weights to the TorchVision SSCD layout."""

import argparse
import re
from pathlib import Path

import torch
from torchvision.models import resnet50

BOTTLENECK_MODULES = {"0": "conv1", "1": "bn1", "3": "conv2", "4": "bn2", "6": "conv3"}
BLOCK = re.compile(r"backbone\.blocks\.([0-3])\.block\1-(\d+)\.(.+)")


def convert_key(key):
    for source, target in (
        ("backbone.initial_block._module.0.", "backbone.conv1."),
        ("backbone.initial_block._module.1.", "backbone.bn1."),
        ("embeddings.1.", "backbone.fc."),
    ):
        if key.startswith(source):
            return target + key[len(source) :]

    match = BLOCK.fullmatch(key)
    if match is None:
        raise ValueError(f"Unsupported Classy key: {key}")
    stage, block, part = match.groups()
    if part.startswith("convolutional_block."):
        _, index, leaf = part.split(".", 2)
        part = f"{BOTTLENECK_MODULES[index]}.{leaf}"
    elif part.startswith("bn."):
        part = "bn3." + part[len("bn.") :]
    elif not part.startswith("downsample."):
        raise ValueError(f"Unsupported ResNet block key: {key}")
    return f"backbone.layer{int(stage) + 1}.{block}.{part}"


def export(path, check_classy):
    suffix = ".classy.pt"
    if not path.name.endswith(suffix):
        raise ValueError(f"Expected a {suffix} file: {path}")
    output = path.with_name(path.name[: -len(suffix)] + ".torchvision.pt")
    if output.exists():
        raise FileExistsError(output)

    source = torch.load(path, map_location="cpu", weights_only=True)
    state = {convert_key(key): tensor for key, tensor in source.items()}
    if len(state) != len(source):
        raise ValueError("Two Classy keys map to the same TorchVision key")

    backbone = resnet50(weights=None, num_classes=512)
    backbone.load_state_dict(
        {key.removeprefix("backbone."): tensor for key, tensor in state.items()},
        strict=True,
    )

    if check_classy:
        from sscd.models.model import Model

        original = Model("CV_RESNET50", 512, 3.0).eval()
        original.load_state_dict(source, strict=True)
        converted = Model("TV_RESNET50", 512, 3.0).eval()
        converted.load_state_dict(state, strict=True)
        rng = torch.Generator().manual_seed(42)
        with torch.inference_mode():
            for shape in ((1, 3, 288, 384), (2, 3, 416, 288), (1, 3, 288, 288)):
                images = torch.randn(shape, generator=rng)
                torch.testing.assert_close(
                    converted(images), original(images), atol=1e-6, rtol=1e-4
                )

    temporary = output.with_suffix(".pt.partial")
    torch.save(state, temporary)
    temporary.rename(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--check-classy", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for path in args.inputs:
        export(path, args.check_classy)


if __name__ == "__main__":
    main()
