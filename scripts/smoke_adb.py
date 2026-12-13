"""冒烟自检：确认 ADB 取帧 + 点击真的能驱动模拟器。

做法：打开系统「设置」→ 截一张 → 用 `AdbExecutor` 点一个列表项 → 再截一张 →
两张图必须不一样。图一样就说明点击没落下去，或者坐标算错了。

不碰游戏，随时可以跑。运行：
    .venv\\Scripts\\python.exe scripts\\smoke_adb.py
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


def _diff(a: np.ndarray, b: np.ndarray) -> float:
    """两帧的平均绝对差（0~255）。"""
    if a.shape != b.shape:
        return 255.0
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main() -> int:
    cap = AdbCapture()
    try:
        serial = cap.client.ensure_device()
        frame, info = cap.grab()
        w, h = frame.shape[1], frame.shape[0]
        print(f"设备 {serial}：真实帧 {w}×{h}（窗口信息 {int(info.width)}×{int(info.height)}）")
        if (w, h) != (1774, 1136):
            print(f"警告：分辨率不是 1774×1136，识别区域和点击坐标都会偏")

        cfg = ActuatorSettings(dry_run=False, target="adb", click_delay_ms=200,
                               jitter_px=0.0, humanize=False)
        ex = AdbExecutor(Layout.android(), SafetyGuard(failsafe_corner=False), cfg)

        problems = ex.preflight()
        for p in problems:
            print("预检：", p)
        if problems:
            return 1

        print("打开系统设置…")
        cap.client.shell("am start -a android.settings.SETTINGS", timeout=10)
        time.sleep(2.5)
        before, _ = cap.grab()

        # 点第一个列表项所在的大致位置（设置页左栏/顶部列表）
        target = (0.5, 0.18)
        px = ex._px(target)
        print(f"点击归一化 {target} → 设备像素 {px}")
        ex.tap(target)
        time.sleep(2.0)
        after, _ = cap.grab()

        d = _diff(before, after)
        print(f"点击前后画面差异：{d:.2f}")
        if d < 0.5:
            print("失败：画面几乎没变，点击可能没生效或坐标算错")
            return 1
        print("ADB 取帧 + 点击链路正常。")
        return 0
    finally:
        cap.close()


if __name__ == "__main__":
    sys.exit(main())
