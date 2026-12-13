"""安卓模拟器执行器：用 `adb shell input` 点按/拖拽。

比 Windows 的 SendInput 干净在两点：
1. **不会漏点到桌面**。输入直接进设备，前台是谁都无所谓——所以 `require_foreground`
   在这里没有意义，也不存在「切窗口失败就放弃操作」这种分支。
2. **坐标是设备像素，不随窗口缩放漂移**。`Layout` 的 0~1 乘上设备分辨率即可。

慢在：每发一个 `input` 都要起一次 adb 子进程，实测约 95~110 ms。
一局 TFT 的操作频率远低于这个量级（准备期 30 秒里几十次点击），够用。

实现细节：
- 点击用 `input swipe x y x y <ms>` 而不是 `input tap`——同点短滑等价于「按下并保持 N ms」，
  游戏 UI 对这种输入更稳，`input tap` 偶尔会被吞。
- 拖拽用 `input swipe`，时长按距离缩放并加随机，避免每次都一模一样。
"""
from __future__ import annotations

import logging
import math
import random
import time

from jccbrain.actuator import actions as A
from jccbrain.actuator.executor import Executor
from jccbrain.actuator.layout import Layout, Point
from jccbrain.actuator.safety import AbortError, SafetyGuard
from jccbrain.core.settings import ActuatorSettings

log = logging.getLogger(__name__)


class AdbExecutor(Executor):
    dry_run = False

    def __init__(self, layout: Layout, guard: SafetyGuard, cfg: ActuatorSettings,
                 adb: str = "", serial: str = ""):
        super().__init__(layout, guard)
        self.cfg = cfg
        self.humanize = getattr(cfg, "humanize", True)
        self.tap_hold_ms = int(getattr(cfg, "tap_hold_ms", 60))
        self.jitter_px = float(getattr(cfg, "jitter_px", 2.0))
        from jccbrain.vision.eye.adb_capture import AdbClient

        self.client = AdbClient(adb or getattr(cfg, "adb_path", ""),
                                serial or getattr(cfg, "serial", ""))
        self._size: tuple[int, int] | None = None

    # ---------------------------------------------------------------- 设备
    @property
    def size(self) -> tuple[int, int]:
        """以真实帧为准。横屏时 `wm size` 报的是竖屏尺寸，按它算坐标会整体错位。"""
        if self._size is None:
            self.client.ensure_device()
            img = self.client.screencap()
            self._size = (img.shape[1], img.shape[0])
        return self._size

    def preflight(self) -> list[str]:
        problems: list[str] = []
        try:
            serial = self.client.ensure_device()
        except Exception as e:  # noqa: BLE001 - 各种 adb 失败都要变成可读提示
            return [f"连接不到安卓设备：{e}"]
        try:
            w, h = self.size
        except Exception as e:  # noqa: BLE001
            return [f"读不到屏幕尺寸：{e}"]
        if w < 800 or h < 600:
            problems.append(f"模拟器分辨率太小（{w}×{h}），请在 MuMu 设置里改成 1774×1136")
        if (w, h) not in ((1774, 1136), (1136, 1774)):
            problems.append(
                f"当前分辨率 {w}×{h} 与原项目拟合的 1774×1136 不一致，"
                "识别区域和点击坐标都会偏；建议改回 1774×1136")
        log.info("安卓执行器就绪：%s，%d×%d", serial, w, h)
        return problems

    def mouse_position(self) -> tuple[float, float]:
        return (0.0, 0.0)

    # ---------------------------------------------------------------- 动作分发
    def _do(self, action: A.Action) -> None:
        lay = self.layout
        match action:
            case A.BuyShop(slot):
                self.tap(lay.shop_slots[slot])
            case A.Reroll():
                self.tap(lay.refresh_button)
            case A.BuyXP():
                self.tap(lay.xp_button)
            case A.ToggleLock():
                self.tap(lay.lock_button)
            case A.SellBench(slot):
                self.swipe(lay.bench_slot(slot), lay.sell_zone)
            case A.BenchToBoard(slot, row, col):
                self.swipe(lay.bench_slot(slot), lay.hex_center(row, col))
            case A.BoardToBench(row, col, slot):
                self.swipe(lay.hex_center(row, col), lay.bench_slot(slot))
            case A.MoveBoard(src, dst):
                self.swipe(lay.hex_center(*src), lay.hex_center(*dst))
            case A.PickAugment(index):
                self.tap(lay.augment_options[index])
            case A.EquipItem(index, row, col, bench_slot):
                # 装备栏 → 单位：长按拖过去。散件落到已穿装备的单位身上会合成。
                target = lay.hex_center(row, col) if row else lay.bench_slot(bench_slot or 0)
                self.swipe(lay.item_slot(index), target, duration_ms=520)
            case A.ClickPoint(point, _label):
                self.tap(point)
            case A.RestoreMouse(_point):
                pass          # 设备上没有「光标归位」这回事
            case A.Wait(seconds):
                self.guard.sleep(seconds)
            case _:
                raise ValueError(f"未知动作 {action}")
        self.guard.sleep(max(self.cfg.click_delay_ms, 0) / 1000)

    def _do_guarded(self, action, event_guard):
        """侦察通道：只允许点击，且发送前后都重新确认急停。"""
        if not isinstance(action, A.ClickPoint):
            raise AbortError("侦察事件保护仅允许点击")
        x, y = self._px(action.point)
        event_guard.begin("click", (x, y), (0.0, 0.0))
        event_guard.check()
        self._input(f"swipe {x} {y} {x} {y} {self.tap_hold_ms}")
        event_guard.finish(event_guard.check)
        self.guard.sleep(max(self.cfg.click_delay_ms, 0) / 1000)

    # ---------------------------------------------------------------- 输入
    def _px(self, p: Point) -> tuple[int, int]:
        w, h = self.size
        x, y = p[0] * w, p[1] * h
        if self.humanize:
            j = max(self.jitter_px, 0.0)
            x += random.uniform(-j, j)
            y += random.uniform(-j, j)
        return (max(0, min(w - 1, int(round(x)))), max(0, min(h - 1, int(round(y)))))

    def _input(self, args: str) -> None:
        self.client.shell(f"input {args}", timeout=8)

    def tap(self, p: Point) -> None:
        x, y = self._px(p)
        hold = self.tap_hold_ms
        if self.humanize:
            hold += random.randint(-12, 18)
        self._input(f"swipe {x} {y} {x} {y} {max(20, hold)}")

    def swipe(self, a: Point, b: Point, duration_ms: int | None = None) -> None:
        (x0, y0), (x1, y1) = self._px(a), self._px(b)
        dist = math.hypot(x1 - x0, y1 - y0)
        # 距离越远拖得越久，再叠一点随机，避免每次轨迹一模一样
        ms = int(duration_ms) if duration_ms else int(min(900, max(140, dist * 0.9)))
        if self.humanize:
            ms = int(ms * random.uniform(0.85, 1.2))
        self._input(f"swipe {x0} {y0} {x1} {y1} {ms}")
        time.sleep(0.02)


def create_adb_executor(cfg: ActuatorSettings, layout: Layout, guard: SafetyGuard) -> AdbExecutor:
    return AdbExecutor(layout, guard, cfg)
