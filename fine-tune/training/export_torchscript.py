"""Export portable TorchScript from a Classy SSCD ResNet-50 checkpoint."""

import argparse
from pathlib import Path

import torch

from sscd.models.model import Model


def export(checkpoint):
    suffix = ".classy.pt"
    if not checkpoint.name.endswith(suffix):
        raise ValueError(f"Expected a {suffix} file: {checkpoint}")
    output = checkpoint.with_name(checkpoint.name[: -len(suffix)] + ".torchscript.pt")
    if output.exists():
        raise FileExistsError(output)

    model = Model("CV_RESNET50", 512, 3.0).eval()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    rng = torch.Generator().manual_seed(42)
    inputs = [
        torch.randn(shape, generator=rng)
        for shape in ((1, 3, 288, 384), (2, 3, 416, 288), (1, 3, 288, 288))
    ]
    temporary = output.with_suffix(".pt.partial")
    with torch.inference_mode():
        traced = torch.jit.trace(model, inputs[0], check_trace=False)
        traced.save(str(temporary))
        restored = torch.jit.load(str(temporary), map_location="cpu").eval()
        for image in inputs:
            vectors = restored(image)
            if vectors.shape != (len(image), 512):
                raise ValueError(f"Unexpected descriptor shape: {vectors.shape}")
            torch.testing.assert_close(vectors, model(image), atol=1e-6, rtol=1e-4)
            torch.testing.assert_close(vectors.norm(dim=1), torch.ones(len(image)))
    temporary.rename(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for checkpoint in args.inputs:
        export(checkpoint)


if __name__ == "__main__":
    main()
