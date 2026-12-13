"""Windows 客户区和窗口枚举。按进程匹配，避开同标题的网页与启动器。"""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import PureWindowsPath

from jccbrain.actuator.window import WindowInfo

_user32 = ctypes.WinDLL('user32', use_last_error=True)
_kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
_dwmapi = ctypes.WinDLL('dwmapi')
_ENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

_user32.EnumWindows.argtypes = (_ENUM, wintypes.LPARAM)
_user32.IsWindowVisible.argtypes = (wintypes.HWND,)
_user32.IsIconic.argtypes = (wintypes.HWND,)
_user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
_user32.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
_user32.GetCursorPos.restype = wintypes.BOOL
_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
_user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
_user32.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
_user32.ShowWindow.restype = wintypes.BOOL
_user32.SetForegroundWindow.argtypes = (wintypes.HWND,)
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.BringWindowToTop.argtypes = (wintypes.HWND,)
_user32.BringWindowToTop.restype = wintypes.BOOL
_user32.AttachThreadInput.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.BOOL)
_user32.AttachThreadInput.restype = wintypes.BOOL
_user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
_user32.GetAsyncKeyState.restype = ctypes.c_short
_kernel32.GetCurrentThreadId.restype = wintypes.DWORD
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
_kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                ctypes.POINTER(wintypes.DWORD))
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
_dwmapi.DwmGetWindowAttribute.argtypes = (wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)


@contextmanager
def _physical_pixels():
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        yield
    finally:
        if previous:
            _user32.SetThreadDpiAwarenessContext(previous)


def _process_name(pid: int) -> str:
    handle = _kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return ''
    try:
        name = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(name))
        if _kernel32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size)):
            return PureWindowsPath(name.value).stem
        return ''
    finally:
        _kernel32.CloseHandle(handle)


def _client_geometry(hwnd: int) -> tuple[int, int, int, int] | None:
    rect = wintypes.RECT()
    origin = wintypes.POINT()
    if not (_user32.GetClientRect(hwnd, ctypes.byref(rect))
            and _user32.ClientToScreen(hwnd, ctypes.byref(origin))):
        return None
    return origin.x, origin.y, rect.right, rect.bottom


def cursor_in(window: WindowInfo) -> tuple[float, float] | None:
    if _user32.GetForegroundWindow() != window.window_id:
        return None
    point = wintypes.POINT()
    with _physical_pixels():
        if not _user32.GetCursorPos(ctypes.byref(point)):
            return None
    x = (point.x - window.x) / window.width
    y = (point.y - window.y) / window.height
    return (x, y) if 0 <= x < 1 and 0 <= y < 1 else None


def locate(owner: str) -> WindowInfo | None:
    matches = []
    key = owner.casefold()

    @_ENUM
    def collect(hwnd, _):
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        name = _process_name(pid.value)
        if name and (key in name.casefold() or (key == '金铲铲' and name.casefold() == 'jkchess_hd')):
            geom = _client_geometry(hwnd)
            if geom and geom[2] >= 200 and geom[3] >= 100:
                title = ctypes.create_unicode_buffer(512)
                _user32.GetWindowTextW(hwnd, title, len(title))
                matches.append(WindowInfo(name, title.value, pid.value, *geom, hwnd))
        return True

    with _physical_pixels():
        _user32.EnumWindows(collect, 0)
    return max(matches, key=lambda w: w.width * w.height, default=None)


def client_crop(window: WindowInfo, frame_width: int, frame_height: int) -> tuple[slice, slice] | None:
    if (frame_width, frame_height) == (window.width, window.height):
        return slice(None), slice(None)
    hwnd = window.window_id
    width, height = int(window.width), int(window.height)
    with _physical_pixels():
        extended, standard = wintypes.RECT(), wintypes.RECT()
        bounds = []
        if _dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(extended), ctypes.sizeof(extended)) == 0:
            bounds.append(extended)
        if _user32.GetWindowRect(hwnd, ctypes.byref(standard)):
            bounds.append(standard)
    for rect in bounds:
        if (rect.right - rect.left, rect.bottom - rect.top) != (frame_width, frame_height):
            continue
        x, y = int(window.x) - rect.left, int(window.y) - rect.top
        if 0 <= x <= frame_width - width and 0 <= y <= frame_height - height:
            return slice(y, y + height), slice(x, x + width)
    return None


# ------------------------------------------------------------------ 鼠标 / 前台

def cursor_position() -> tuple[float, float]:
    """当前光标物理屏幕坐标。DPI 感知已切到物理像素，和 WindowInfo 同一坐标系。"""
    point = wintypes.POINT()
    with _physical_pixels():
        if not _user32.GetCursorPos(ctypes.byref(point)):
            return (0.0, 0.0)
    return (float(point.x), float(point.y))


def foreground_window() -> int:
    return int(_user32.GetForegroundWindow() or 0)


def is_foreground(hwnd: int) -> bool:
    return foreground_window() == int(hwnd)


def activate_window(hwnd: int) -> bool:
    """把窗口切到前台。

    SetForegroundWindow 受前台锁限制（只有「当前前台进程」或「刚收到用户输入的进程」才能调用）。
    AttachThreadInput 把本线程挂到前台线程的输入队列上绕过这个限制；仍失败时补一次 ALT 轻敲，
    这是 Windows 认可的解锁手势。
    """
    hwnd = int(hwnd)
    if is_foreground(hwnd):
        return True
    with _physical_pixels():
        if _user32.IsIconic(hwnd):
            _user32.ShowWindow(hwnd, 9)          # SW_RESTORE
        fore = foreground_window()
        fore_tid = _user32.GetWindowThreadProcessId(fore, None) if fore else 0
        my_tid = _kernel32.GetCurrentThreadId()
        attached = bool(fore_tid) and fore_tid != my_tid and bool(
            _user32.AttachThreadInput(my_tid, fore_tid, True))
        try:
            _user32.BringWindowToTop(hwnd)
            _user32.SetForegroundWindow(hwnd)
            if not is_foreground(hwnd):
                _tap_alt()
                _user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                _user32.AttachThreadInput(my_tid, fore_tid, False)
    return is_foreground(hwnd)


_VK_MENU = 0x12
_KEYEVENTF_KEYUP = 0x0002


def _tap_alt() -> None:
    _user32.keybd_event(_VK_MENU, 0, 0, 0)
    _user32.keybd_event(_VK_MENU, 0, _KEYEVENTF_KEYUP, 0)


def key_pressed(vk: int) -> bool:
    """轮询式读键：比 RegisterHotKey 简单，且不需要消息循环（游戏窗口在前台也能读）。"""
    return bool(_user32.GetAsyncKeyState(vk) & 0x8000)
