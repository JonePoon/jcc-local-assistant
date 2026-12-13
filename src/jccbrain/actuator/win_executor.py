"""Windows 执行器：用 SendInput 发真实鼠标事件（替代 macOS 的 Quartz CGEvent）。

为什么是 SendInput 而不是 PostMessage：
- 金铲铲 PC 版是 Chromium/游戏引擎窗口，`WM_LBUTTONDOWN` 这类窗口消息大多被引擎忽略；
  SendInput 走的是 win32k 的输入栈，和真实鼠标在应用看来没有区别。
- 代价是只能打到**前台窗口**，所以每次操作前都要确认游戏在前台，否则会把点击漏到桌面上。

所有坐标都来自 `Layout`（客户区相对 0~1），经 `WindowInfo.to_screen()` 换算成物理屏幕像素。
DPI 一律按 per-monitor-v2 处理，和取帧（WGC 客户区裁剪）保持同一坐标系。

人类化（`humanize=True`）：
- 移动用缓出分段，不是瞬移；
- 落点加 `jitter_px` 抖动；
- 按下前有 `hover_settle_ms` 停顿，按住时长随机；
- 拖拽走三次贝塞尔曲线，步长和耗时都带随机。
目的是让输入在时序上更像人，而不是为了绕过任何东西——它也确实不保证能绕过。
"""
from __future__ import annotations

import ctypes
import logging
import math
import random
import time
from ctypes import wintypes

from jccbrain.actuator import actions as A
from jccbrain.actuator.executor import Executor
from jccbrain.actuator.layout import Layout, Point
from jccbrain.actuator.safety import AbortError, SafetyGuard
from jccbrain.actuator.window import WindowLocator
from jccbrain.core.settings import ActuatorSettings

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ SendInput
ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


_user32 = ctypes.WinDLL('user32', use_last_error=True)
_user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
_user32.SendInput.restype = wintypes.UINT
_user32.GetSystemMetrics.argtypes = (ctypes.c_int,)
_user32.GetSystemMetrics.restype = ctypes.c_int


def _virtual_screen() -> tuple[int, int, int, int]:
    return (_user32.GetSystemMetrics(SM_XVIRTUALSCREEN),
            _user32.GetSystemMetrics(SM_YVIRTUALSCREEN),
            max(_user32.GetSystemMetrics(SM_CXVIRTUALSCREEN), 1),
            max(_user32.GetSystemMetrics(SM_CYVIRTUALSCREEN), 1))


def _to_absolute(x: float, y: float) -> tuple[int, int]:
    """物理屏幕像素 → SendInput 绝对坐标（虚拟桌面 0~65535）。"""
    vx, vy, vw, vh = _virtual_screen()
    nx = int(round((x - vx) * 65535.0 / max(vw - 1, 1)))
    ny = int(round((y - vy) * 65535.0 / max(vh - 1, 1)))
    return max(0, min(65535, nx)), max(0, min(65535, ny))


def _send_mouse(flags: int, x: float | None = None, y: float | None = None) -> bool:
    inp = INPUT(type=INPUT_MOUSE)
    if x is not None and y is not None:
        inp.u.mi.dx, inp.u.mi.dy = _to_absolute(x, y)
        flags |= MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    inp.u.mi.dwFlags = flags
    sent = _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    if sent != 1:
        log.debug("SendInput 失败，GetLastError=%s", ctypes.get_last_error())
        return False
    return True


# ------------------------------------------------------------------ 缓动

def _ease_out(t: float) -> float:
    return 1.0 - (1.0 - t) ** 2


def _bezier(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    u = 1.0 - t
    return (u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
            u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1])


class WinExecutor(Executor):
    """SendInput 版执行器。只在 Windows 上可用。"""

    dry_run = False

    def __init__(self, layout: Layout, guard: SafetyGuard, cfg: ActuatorSettings,
                 locator: WindowLocator | None = None):
        super().__init__(layout, guard)
        self.cfg = cfg
        self.locator = locator or WindowLocator(cfg.window_owner)
        self.humanize = getattr(cfg, 'humanize', True)
        self.require_foreground = getattr(cfg, 'require_foreground', True)
        self.hover_settle_ms = getattr(cfg, 'hover_settle_ms', 70)

    # -------------------------------------------------------------- 前置检查
    def preflight(self) -> list[str]:
        problems: list[str] = []
        win = self.locator.find(0)
        if not win:
            problems.append(f"找不到游戏窗口（进程名包含「{self.cfg.window_owner}」）")
            return problems
        if win.width < 400 or win.height < 300:
            problems.append(f"游戏窗口太小（{int(win.width)}×{int(win.height)}），请切到窗口模式并放大")
        vx, vy, vw, vh = _virtual_screen()
        if not (vx <= win.x <= vx + vw and vy <= win.y <= vy + vh):
            problems.append("游戏窗口不在任何显示器范围内")
        return problems

    def mouse_position(self) -> tuple[float, float]:
        from jccbrain.actuator.win_window import cursor_position

        return cursor_position()

    # -------------------------------------------------------------- 动作分发
    def _do(self, action: A.Action) -> None:
        lay = self.layout
        match action:
            case A.BuyShop(slot):
                self.click(lay.shop_slots[slot])
            case A.Reroll():
                self.click(lay.refresh_button)
            case A.BuyXP():
                self.click(lay.xp_button)
            case A.ToggleLock():
                self.click(lay.lock_button)
            case A.SellBench(slot):
                self.drag(lay.bench_slot(slot), lay.sell_zone)
            case A.BenchToBoard(slot, row, col):
                self.drag(lay.bench_slot(slot), lay.hex_center(row, col))
            case A.BoardToBench(row, col, slot):
                self.drag(lay.hex_center(row, col), lay.bench_slot(slot))
            case A.MoveBoard(src, dst):
                self.drag(lay.hex_center(*src), lay.hex_center(*dst))
            case A.PickAugment(index):
                self.click(lay.augment_options[index])
            case A.EquipItem(index, row, col, bench_slot):
                target = lay.hex_center(row, col) if row else lay.bench_slot(bench_slot or 0)
                self.drag(lay.item_slot(index), target)
            case A.ClickPoint(point, _label):
                self.click(point)
            case A.RestoreMouse(screen_point):
                _send_mouse(MOUSEEVENTF_MOVE, *screen_point)
            case A.Wait(seconds):
                self.guard.sleep(seconds)
            case _:
                raise ValueError(f"未知动作 {action}")
        self.guard.sleep(max(self.cfg.click_delay_ms, 0) / 1000)

    def _do_guarded(self, action, event_guard):
        """侦察通道：只允许点击和鼠标归位，且每一步之间都重新确认急停。"""
        if isinstance(action, A.ClickPoint):
            point = self._screen(action.point)
            event_guard.begin('click', point, (0., 0.))
            down = False
            try:
                event_guard.check()
                _send_mouse(MOUSEEVENTF_MOVE, *point)
                time.sleep(.02)
                event_guard.check()
                _send_mouse(MOUSEEVENTF_LEFTDOWN, *point)
                down = True
                time.sleep(.03 + random.uniform(0, .02))
                event_guard.check()
                _send_mouse(MOUSEEVENTF_LEFTUP, *point)
                down = False
            finally:
                if down:
                    _send_mouse(MOUSEEVENTF_LEFTUP, *point)
        elif isinstance(action, A.RestoreMouse):
            event_guard.begin('restore', action.screen_point, (0., 0.))
            event_guard.check()
            _send_mouse(MOUSEEVENTF_MOVE, *action.screen_point)
        else:
            raise AbortError('侦察事件保护仅允许点击/鼠标恢复')
        event_guard.finish(event_guard.check)
        self.guard.sleep(max(self.cfg.click_delay_ms, 0) / 1000)

    # -------------------------------------------------------------- 坐标与前台
    def _window(self):
        win = self.locator.find()
        if not win:
            raise AbortError("游戏窗口不见了")
        return win

    def ensure_foreground(self) -> None:
        """SendInput 只打前台窗口。不确保的话点击会漏到桌面/其他应用。"""
        from jccbrain.actuator.win_window import activate_window, is_foreground

        win = self._window()
        if is_foreground(win.window_id):
            return
        if not self.require_foreground:
            return
        if not activate_window(win.window_id):
            raise AbortError("无法把游戏窗口切到前台，已放弃操作（防止误点桌面）")

    def _screen(self, p: Point) -> Point:
        win = self._window()
        x, y = win.to_screen(*p)
        if self.humanize:
            j = max(self.cfg.jitter_px, 0.0)
            x += random.uniform(-j, j)
            y += random.uniform(-j, j)
        return (x, y)

    # -------------------------------------------------------------- 鼠标
    def _glide(self, x0: float, y0: float, x1: float, y1: float, steps: int, total_s: float) -> None:
        for i in range(1, steps + 1):
            t = _ease_out(i / steps)
            _send_mouse(MOUSEEVENTF_MOVE, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            self.guard.sleep(total_s / steps)

    def click(self, p: Point) -> None:
        self.ensure_foreground()
        tx, ty = self._screen(p)
        if self.humanize:
            from jccbrain.actuator.win_window import cursor_position

            x0, y0 = cursor_position()
            dist = math.hypot(tx - x0, ty - y0)
            if dist > 8:
                steps = max(4, min(14, int(dist / 28)))
                self._glide(x0, y0, tx, ty, steps, random.uniform(0.05, 0.12))
            self.guard.sleep(random.uniform(0.4, 1.0) * max(self.hover_settle_ms, 0) / 1000)
        else:
            _send_mouse(MOUSEEVENTF_MOVE, tx, ty)
            time.sleep(0.02)
        _send_mouse(MOUSEEVENTF_LEFTDOWN, tx, ty)
        time.sleep(random.uniform(0.028, 0.062) if self.humanize else 0.03)
        _send_mouse(MOUSEEVENTF_LEFTUP, tx, ty)

    def drag(self, a: Point, b: Point) -> None:
        self.ensure_foreground()
        (x0, y0), (x1, y1) = self._screen(a), self._screen(b)
        if self.humanize:
            from jccbrain.actuator.win_window import cursor_position

            cx, cy = cursor_position()
            self._glide(cx, cy, x0, y0, max(4, min(12, int(math.hypot(x0 - cx, y0 - cy) / 28) or 4)),
                        random.uniform(0.05, 0.1))
            self.guard.sleep(random.uniform(0.03, 0.07))
        else:
            _send_mouse(MOUSEEVENTF_MOVE, x0, y0)
            time.sleep(0.03)

        _send_mouse(MOUSEEVENTF_LEFTDOWN, x0, y0)
        self.guard.sleep(random.uniform(0.05, 0.09) if self.humanize else 0.06)

        steps = max(self.cfg.drag_steps, 2)
        dist = math.hypot(x1 - x0, y1 - y0)
        if self.humanize:
            # 控制点往垂直方向随机偏一点，轨迹是弯的而不是直线
            bend = min(dist * 0.18, 60.0) * random.uniform(-1, 1)
            nx, ny = (-(y1 - y0) / (dist or 1), (x1 - x0) / (dist or 1))
            p1 = (x0 + (x1 - x0) / 3 + nx * bend, y0 + (y1 - y0) / 3 + ny * bend)
            p2 = (x0 + 2 * (x1 - x0) / 3 + nx * bend * 0.6, y0 + 2 * (y1 - y0) / 3 + ny * bend * 0.6)
            step_s = random.uniform(0.009, 0.016)
            for i in range(1, steps + 1):
                px, py = _bezier((x0, y0), p1, p2, (x1, y1), i / steps)
                _send_mouse(MOUSEEVENTF_MOVE, px, py)
                self.guard.sleep(step_s)
        else:
            for i in range(1, steps + 1):
                t = i / steps
                _send_mouse(MOUSEEVENTF_MOVE, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
                self.guard.sleep(0.012)
        self.guard.sleep(random.uniform(0.04, 0.08) if self.humanize else 0.05)
        _send_mouse(MOUSEEVENTF_LEFTUP, x1, y1)


def create_win_executor(cfg: ActuatorSettings, layout: Layout, guard: SafetyGuard,
                        locator: WindowLocator | None = None) -> WinExecutor:
    return WinExecutor(layout, guard, cfg, locator)
