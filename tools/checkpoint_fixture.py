# /// script
# requires-python = "==3.13.*"
# dependencies = ["torch"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cuda" }
#
# [[tool.uv.index]]
# name = "pytorch-cuda"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
import collections
from pathlib import Path

import torch

root = Path(__file__).resolve().parent.parent
fixture_path = root / "src" / "engine" / "fixtures" / "checkpoint.pth"


def main() -> None:
    weight = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 8 - 1
    layer = collections.OrderedDict()
    layer["weight"] = weight
    layer["bias"] = torch.tensor([0.25, -0.5], dtype=torch.float32)
    layer["half"] = torch.tensor([1.5, -2.0, 65504.0], dtype=torch.float16)
    layer["brain"] = torch.tensor([3.0, -0.125], dtype=torch.bfloat16)
    layer["count"] = torch.tensor(7, dtype=torch.int64)
    shared = torch.arange(10, dtype=torch.float32) * 0.5
    layer["view"] = shared[2:7]
    layer["whole"] = shared
    state = {
        "network": layer,
        "optimizer": {"param_groups": [{"lr": 0.001, "betas": (0.9, 0.999), "flag": None}]},
        "epoch": 12,
    }

    torch.save(state, fixture_path)

    print(fixture_path.name, fixture_path.stat().st_size)


main()
