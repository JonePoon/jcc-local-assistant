"""从安卓模拟器（MuMu / 雷电 / 夜神）通过 ADB 取帧。

比 Windows 窗口捕获（WGC）好在：
- 不依赖窗口焦点，最小化/被遮挡都能截；
- 分辨率固定，坐标标定一次长期有效；
- 走的是设备侧，不会把点击漏到桌面。

代价是慢：`exec-out screencap` 一次约 350~650 ms（PNG 编码在设备侧做）。
所以默认用 **raw** 格式（`screencap` 不带 `-p`），省掉 PNG 压缩，实测 1774×1136 约 250~380 ms。

raw 帧格式：小端 uint32 头部 + RGBA8888 像素。
Android 8 及以前头部 12 字节（w, h, format），9 以后 16 字节（多一个 colorspace）。
这里按「总长度 − 头部 == w*h*4」反推，两种都能吃。

**颜色**：整个视觉管道用 BGR（`cv2.COLOR_BGR2GRAY` 那条链），
而 screencap 给的是 RGBA，所以这里要倒一次通道，返回 BGR。
"""
from __future__ import annotations

import logging
import os
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jccbrain.actuator.window import WindowInfo
from jccbrain.vision.eye.capture import CaptureError

log = logging.getLogger(__name__)

# MuMu 各版本的默认 ADB 端口（实例 0 起）
MUMU_PORTS = (16384, 16416, 16448, 7555, 5555)
DEFAULT_TIMEOUT_S = 8.0


def find_adb(explicit: str = "") -> str:
    """找 adb.exe：显式配置 > 环境变量 > MuMu 自带 > Android SDK > PATH。"""
    candidates = []
    if explicit:
        candidates.append(explicit)
    if env := os.environ.get("JCC_ADB"):
        candidates.append(env)
    candidates += [
        r"E:\游戏\MuMuPlayer\nx_main\adb.exe",
        r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
        r"D:\android-sdk\platform-tools\adb.exe",
        r"C:\android-sdk\platform-tools\adb.exe",
    ]
    # MuMu 的 nx_device/<版本>/shell/adb.exe，版本号会变，扫一遍
    for base in (Path(r"E:\游戏\MuMuPlayer\nx_device"), Path(r"C:\Program Files\Netease")):
        if base.is_dir():
            candidates += [str(p) for p in sorted(base.glob("*/shell/adb.exe"))]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    if found := shutil.which("adb"):
        return found
    raise CaptureError("找不到 adb.exe：请装 Android SDK platform-tools，或设置环境变量 JCC_ADB")


@dataclass
class DeviceInfo:
    serial: str
    width: int
    height: int


class AdbClient:
    """一层薄封装：把 adb 调用、超时、串号都收在这里。"""

    def __init__(self, adb: str = "", serial: str = "", timeout_s: float = DEFAULT_TIMEOUT_S):
        self.adb = find_adb(adb)
        self.timeout_s = timeout_s
        self.serial = serial or os.environ.get("JCC_SERIAL", "")
        self._resolved = False

    # ---------------------------------------------------------------- 底层
    def _run(self, args: list[str], timeout: float | None = None, binary: bool = False):
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + args
        try:
            out = subprocess.run(cmd, capture_output=True, timeout=timeout or self.timeout_s,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as e:
            raise CaptureError(f"adb 超时：{' '.join(args[:2])}") from e
        except OSError as e:
            raise CaptureError(f"adb 启动失败：{e}") from e
        if out.returncode != 0:
            msg = (out.stderr or out.stdout or b"").decode("utf-8", "replace").strip()
            raise CaptureError(f"adb 返回 {out.returncode}：{msg[:200]}")
        return out.stdout if binary else out.stdout.decode("utf-8", "replace")

    def shell(self, command: str, timeout: float | None = None) -> str:
        return self._run(["shell", command], timeout=timeout)

    # ---------------------------------------------------------------- 设备
    def devices(self) -> list[str]:
        text = self._run(["devices"])
        out = []
        for line in text.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                out.append(parts[0])
        return out

    def ensure_device(self) -> str:
        """挑一个可用设备；没有就连 MuMu 的常用端口。"""
        if self._resolved and self.serial:
            return self.serial
        found = self.devices()
        if self.serial and self.serial in found:
            self._resolved = True
            return self.serial
        if found:
            self.serial = found[0]
            self._resolved = True
            return self.serial
        for port in MUMU_PORTS:
            target = f"127.0.0.1:{port}"
            try:
                self._run(["connect", target], timeout=3)
            except CaptureError:
                continue
            if target in self.devices():
                self.serial = target
                self._resolved = True
                log.info("已连接模拟器 ADB：%s", target)
                return target
        raise CaptureError(
            "没有可用的安卓设备：确认模拟器已启动，且在设置里打开了 ADB 调试"
            f"（试过的端口：{', '.join(str(p) for p in MUMU_PORTS)}）")

    def screen_size(self) -> tuple[int, int]:
        text = self.shell("wm size").strip()
        # 形如 "Physical size: 1774x1136"（可能有 Override size 行，取最后一行）
        for line in reversed(text.splitlines()):
            if ":" in line:
                spec = line.split(":")[-1].strip()
                if "x" in spec:
                    w, h = spec.split("x")[:2]
                    try:
                        return int(w), int(h)
                    except ValueError:
                        continue
        raise CaptureError(f"读不出屏幕尺寸：{text[:120]}")

    # ---------------------------------------------------------------- 截图
    def screencap(self, timeout: float = 10.0) -> np.ndarray:
        """raw 截图 → BGR ndarray。失败时退回 PNG。"""
        try:
            data = self._run(["exec-out", "screencap"], timeout=timeout, binary=True)
            return _parse_raw(data)
        except CaptureError as e:
            log.debug("raw 截图失败，退回 PNG：%s", e)
        data = self._run(["exec-out", "screencap", "-p"], timeout=timeout, binary=True)
        return _parse_png(data)


def _parse_raw(data: bytes) -> np.ndarray:
    if len(data) < 16:
        raise CaptureError(f"raw 截图太短（{len(data)} 字节）")
    w, h, _fmt = struct.unpack("<III", data[:12])
    if w <= 0 or h <= 0 or w > 20000 or h > 20000:
        raise CaptureError(f"raw 截图头部异常：{w}×{h}")
    need = w * h * 4
    for header in (12, 16):
        if len(data) - header == need:
            buf = np.frombuffer(data, dtype=np.uint8, count=need, offset=header)
            rgba = buf.reshape(h, w, 4)
            # RGBA → BGR（整条视觉管道要 BGR）
            return np.ascontiguousarray(rgba[:, :, [2, 1, 0]])
    raise CaptureError(f"raw 截图长度对不上：{len(data)} 字节，期望 {need}+12/16")


def _parse_png(data: bytes) -> np.ndarray:
    import cv2

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise CaptureError("PNG 解码失败")
    return np.ascontiguousarray(img)          # cv2 解出来就是 BGR


class AdbCapture:
    """和 `WinWindowCapture` / `WindowCapture` 保持同样的 `grab() -> (img, info)` 接口。"""

    def __init__(self, adb: str = "", serial: str = "", timeout_s: float = DEFAULT_TIMEOUT_S):
        self.client = AdbClient(adb, serial, timeout_s)
        self.locator = _AdbLocator(self)      # 兼容调用方对 `.locator.find()` 的期待
        self._size: tuple[int, int] | None = None

    @property
    def size(self) -> tuple[int, int]:
        """**以真实帧为准**，不用 `wm size`。

        横屏应用在 `wm size` 里仍报竖屏（1136×1774），而实际帧是 1774×1136。
        按 `wm size` 算坐标会让每一次点击都错位，所以这里宁可多截一帧。
        """
        if self._size is None:
            img = self.client.screencap()
            self._size = (img.shape[1], img.shape[0])
        return self._size

    def grab(self, *, timeout_s: float | None = None) -> tuple[np.ndarray, WindowInfo]:
        self.client.ensure_device()
        img = self.client.screencap(timeout_s or 10.0)
        h, w = img.shape[:2]
        self._size = (w, h)
        return img, self.locator.find()

    def close(self) -> None:
        """ADB 是无状态的，没有需要释放的会话。留着接口是为了对齐 WGC 的用法。"""


class _AdbLocator:
    """把设备伪装成「窗口」，让只认 WindowInfo 的旧代码不用改。"""

    def __init__(self, capture: AdbCapture):
        self.capture = capture

    def find(self, max_age_s: float = 1.0) -> WindowInfo:
        try:
            w, h = self.capture.size
        except CaptureError:
            w, h = 0, 0
        return WindowInfo(owner="MuMu", title="安卓模拟器", pid=0,
                          x=0.0, y=0.0, width=float(w), height=float(h), window_id=0)

    def activate(self) -> bool:
        """设备不需要「切前台」——这正是不容易误点桌面操作的原因。"""
        return True
