"""把 regions.json 的每个区域从当前画面裁出来存图，用来肉眼核对区域对不对。

区域是相对整帧的 0~1，原项目按 1774×1136 拟合。裁出来看就知道是「框偏了」还是「OCR 读不出」。

    .venv\\Scripts\\python.exe scripts/dump_regions.py [区域名...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from jccbrain.core import paths  # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture  # noqa: E402

REGIONS = Path(__file__).resolve().parent.parent / "src/jccbrain/vision/eye/regions.json"


def main(argv: list[str]) -> int:
    wanted = set(argv) or None
    spec = json.loads(REGIONS.read_text(encoding="utf-8"))["regions"]
    overlay = paths.var_dir() / "regions.json"
    if overlay.is_file():
        spec = {**spec, **json.loads(overlay.read_text(encoding="utf-8")).get("regions", {})}
        print(f"已叠加覆盖：{overlay}")

    cap = AdbCapture()
    try:
        frame, _ = cap.grab()
    finally:
        cap.close()
    h, w = frame.shape[:2]
    out = paths.var_dir() / "probe" / "regions"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "_full.png"), frame)
    print(f"整帧 {w}×{h} → {out / '_full.png'}")

    for name, r in spec.items():
        if wanted and name not in wanted:
            continue
        x0 = int(r["x"] * w)
        y0 = int(r["y"] * h)
        x1 = int((r["x"] + r["w"]) * w)
        y1 = int((r["y"] + r["h"]) * h)
        patch = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if patch.size == 0:
            print(f"{name:16s} 区域为空：{r}")
            continue
        # 放大 4 倍便于肉眼看
        big = cv2.resize(patch, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        path = out / f"{name}.png"
        cv2.imwrite(str(path), big)
        print(f"{name:16s} 像素 ({x0},{y0})-({x1},{y1})  {patch.shape[1]}×{patch.shape[0]}  → {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
