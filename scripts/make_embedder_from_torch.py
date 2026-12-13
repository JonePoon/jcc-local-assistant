"""把 torchvision 的 MobileNetV3-Small 转成 `unit_embedder` 用的特征 ONNX。

`prepare_pc_embedder.py` 期望的是一个已经裁到 `/neck/Flatten_output_0` 的 ONNX，
并校验特定 sha256（作者本地那份）。这里换条路：直接从 torchvision 官方权重导出同样的子图，
跳过 sha256 校验，输出同名模型给 `available_model()` 用。

    .venv\\Scripts\\python.exe scripts/make_embedder_from_torch.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import onnx
import torch
from torch import nn

from jccbrain.core import paths
from jccbrain.vision.eye.unit_embedder import MODEL_NAME, UnitEmbedder


class Features(nn.Module):
    """只保留 features + avgpool，输出 576 维（MobileNetV3-Small 的 neck 输入）。"""

    def __init__(self, backbone):
        super().__init__()
        self.features = backbone.features
        self.avgpool = backbone.avgpool

    def forward(self, x):
        return self.avgpool(self.features(x)).flatten(1)


def main() -> int:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
    feats = Features(net).eval()

    out = paths.var_dir() / "models" / MODEL_NAME
    out.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(feats, dummy, str(out), input_names=["input"], output_names=["features"],
                      opset_version=13, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(out)))

    emb = UnitEmbedder(out)
    vec = emb.extract(np.zeros((224, 224, 3), np.uint8))
    print(f"{out}  {out.stat().st_size:,} bytes")
    print(f"特征维度 {vec.shape} 有限值={bool(np.all(np.isfinite(vec)))}")
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        print("失败：模型输出不可用")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
