"""冒烟自检：真的动一下鼠标，确认 SendInput 通路和坐标换算在这台机器上成立。

不碰游戏、不点任何东西，只是把光标移到屏幕上的几个点再移回原位。
运行：.venv\\Scripts\\python.exe scripts\\smoke_sendinput.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jccbrain.actuator import win_executor as we          # noqa: E402
from jccbrain.actuator.win_window import cursor_position  # noqa: E402


def main() -> int:
    vx, vy, vw, vh = we._virtual_screen()
    print(f"虚拟桌面：原点 ({vx}, {vy})，尺寸 {vw}×{vh}")
    home = cursor_position()
    print(f"当前光标：{home}")
    failures = 0
    targets = [
        (vx + vw * 0.25, vy + vh * 0.25),
        (vx + vw * 0.75, vy + vh * 0.25),
        (vx + vw * 0.75, vy + vh * 0.75),
        (vx + vw * 0.25, vy + vh * 0.75),
    ]
    try:
        for tx, ty in targets:
            ok = we._send_mouse(we.MOUSEEVENTF_MOVE, tx, ty)
            time.sleep(0.12)
            gx, gy = cursor_position()
            dx, dy = abs(gx - tx), abs(gy - ty)
            status = "OK " if ok and dx <= 2 and dy <= 2 else "FAIL"
            if status == "FAIL":
                failures += 1
            print(f"{status} 目标 ({tx:7.1f},{ty:7.1f}) → 实际 ({gx:7.1f},{gy:7.1f}) 偏差 ({dx:.1f},{dy:.1f})")
    finally:
        we._send_mouse(we.MOUSEEVENTF_MOVE, *home)
        time.sleep(0.1)
        print(f"已移回 {cursor_position()}")

    if failures:
        print(f"\n{failures} 个点偏差过大：可能不是 DPI 感知、或虚拟桌面尺寸读错")
        return 1
    print("\nSendInput 通路正常。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
