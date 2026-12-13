"""在「赛季玩法」页选中标准排位并点开始游戏。

只做这一件事：点「标准排位」→ 截图确认 → 点「开始游戏」→ 截图确认。
每一步都截图落盘，便于事后核对点得对不对。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np                                          # noqa: E402

from jccbrain.actuator.adb_executor import AdbExecutor      # noqa: E402
from jccbrain.actuator.layout import Layout                 # noqa: E402
from jccbrain.actuator.safety import SafetyGuard            # noqa: E402
from jccbrain.core.settings import ActuatorSettings         # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture      # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "var" / "probe"

# 赛季玩法页上的两个目标（归一化，按 1774×1136 量出来的）
RANKED_STD = (0.3225, 0.6013)      # 「标准排位」
START_BTN = (0.8970, 0.9225)       # 右下「开始游戏」


def save(cap, name):
    img, _ = cap.grab()
    import cv2
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    cv2.imwrite(str(p), img)
    return img, p


def main() -> int:
    cap = AdbCapture()
    cfg = ActuatorSettings(dry_run=False, target="adb", click_delay_ms=300,
                           jitter_px=0.0, humanize=False)
    ex = AdbExecutor(Layout.android(), SafetyGuard(failsafe_corner=False), cfg)
    try:
        print("设备:", cap.client.ensure_device(), "尺寸:", cap.size)

        _, p0 = save(cap, "rank-0-before")
        print("初始截图:", p0)

        print(f"点「标准排位」{RANKED_STD} → 像素 {ex._px(RANKED_STD)}")
        ex.tap(RANKED_STD)
        time.sleep(1.2)
        _, p1 = save(cap, "rank-1-std-selected")
        print("选中后截图:", p1)

        print(f"点「开始游戏」{START_BTN} → 像素 {ex._px(START_BTN)}")
        ex.tap(START_BTN)
        time.sleep(2.5)
        _, p2 = save(cap, "rank-2-after-start")
        print("点开始后截图:", p2)
        return 0
    finally:
        cap.close()


if __name__ == "__main__":
    sys.exit(main())
