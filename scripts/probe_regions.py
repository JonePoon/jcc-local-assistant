"""安卓版界面坐标实测工具。

原项目 `regions.json` 是按 iOS/PlayCover 版拟合的，安卓版 UI 布局不一样
（金币在顶部、商店在底部左侧、等级经验在底部左角）。
这个脚本把当前画面存下来，并在上面画出候选网格，方便量真实坐标。

用法：
    python scripts/probe_regions.py            # 存一张并打印尺寸
    python scripts/probe_regions.py --grid     # 额外输出带网格的图
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2                                                  # noqa: E402
import numpy as np                                          # noqa: E402

from jccbrain.core import paths                             # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="probe")
    ap.add_argument("--grid", action="store_true", help="叠加 0.1 网格与坐标标注")
    args = ap.parse_args()

    out = paths.var_dir() / "probe"
    out.mkdir(parents=True, exist_ok=True)
    cap = AdbCapture()
    try:
        img, _ = cap.grab()
    finally:
        cap.close()

    h, w = img.shape[:2]
    print(f"画面 {w}×{h}")
    p = out / f"{args.name}.png"
    cv2.imwrite(str(p), img)
    print("原图:", p)

    if args.grid:
        g = img.copy()
        for i in range(1, 10):
            x = int(w * i / 10)
            y = int(h * i / 10)
            cv2.line(g, (x, 0), (x, h), (0, 255, 0), 1)
            cv2.line(g, (0, y), (w, y), (0, 255, 0), 1)
            cv2.putText(g, f"{i/10:.1f}", (x + 3, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(g, f"{i/10:.1f}", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 255, 0), 1, cv2.LINE_AA)
        pg = out / f"{args.name}-grid.png"
        cv2.imwrite(str(pg), g)
        print("网格图:", pg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
