"""Windows 执行器：坐标换算、动作分发、前台保护、急停语义。

不真的点鼠标：把 `_send_mouse` 换成记录器，只验证「发的是什么」。
"""
from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="只在 Windows 上有意义")

from jccbrain.actuator import actions as A
from jccbrain.actuator.layout import Layout
from jccbrain.actuator.safety import AbortError, SafetyGuard
from jccbrain.core.settings import ActuatorSettings

from jccbrain.actuator import win_executor as we


@pytest.fixture
def sent(monkeypatch):
    """记录所有 SendInput 调用：(flags, x, y)。"""
    log = []

    def fake(flags, x=None, y=None):
        log.append((flags, x, y))
        return True

    monkeypatch.setattr(we, "_send_mouse", fake)
    monkeypatch.setattr(we, "_virtual_screen", lambda: (0, 0, 1920, 1080))
    return log


@pytest.fixture
def ex(sent, monkeypatch):
    cfg = ActuatorSettings(dry_run=False, click_delay_ms=0, jitter_px=0, drag_steps=3,
                           humanize=False, hover_settle_ms=0)
    e = we.WinExecutor(Layout(), SafetyGuard(failsafe_corner=False), cfg)
    # 不碰真窗口
    monkeypatch.setattr(e, "ensure_foreground", lambda: None)
    monkeypatch.setattr(e, "_window", lambda: type("W", (), {"to_screen": lambda self, rx, ry: (rx * 1000, ry * 1000)})())
    return e


# ---------------------------------------------------------------- 坐标换算

def test_to_absolute_endpoints(sent):
    assert we._to_absolute(0, 0) == (0, 0)
    assert we._to_absolute(1919, 1079) == (65535, 65535)


def test_to_absolute_midpoint(sent):
    # 归一化到 0~65535，所以屏幕正中略高于 32767（分母是 w-1）
    nx, ny = we._to_absolute(960, 540)
    assert 32760 <= nx <= 32800
    assert 32760 <= ny <= 32800


def test_to_absolute_clamps_outside(sent):
    assert we._to_absolute(-500, -500) == (0, 0)
    assert we._to_absolute(9999, 9999) == (65535, 65535)


def test_to_absolute_respects_virtual_origin(monkeypatch):
    # 副屏在左侧时虚拟桌面原点是负数
    monkeypatch.setattr(we, "_virtual_screen", lambda: (-1920, 0, 3840, 1080))
    assert we._to_absolute(-1920, 0) == (0, 0)
    assert we._to_absolute(1919, 0) == (65535, 0)


# ---------------------------------------------------------------- 动作分发

def _click_pairs(sent):
    return [(x, y) for flags, x, y in sent if flags & we.MOUSEEVENTF_LEFTDOWN]


def test_buy_shop_clicks_slot(ex, sent):
    ex._do(A.BuyShop(2))
    assert _click_pairs(sent) == [tuple(v * 1000 for v in ex.layout.shop_slots[2])]


def test_reroll_and_xp(ex, sent):
    ex._do(A.Reroll())
    ex._do(A.BuyXP())
    assert _click_pairs(sent) == [
        tuple(v * 1000 for v in ex.layout.refresh_button),
        tuple(v * 1000 for v in ex.layout.xp_button),
    ]


def test_every_click_has_a_matching_release(ex, sent):
    ex._do(A.BuyShop(0))
    downs = [f for f, _x, _y in sent if f & we.MOUSEEVENTF_LEFTDOWN]
    ups = [f for f, _x, _y in sent if f & we.MOUSEEVENTF_LEFTUP]
    assert len(downs) == len(ups) == 1


def test_drag_presses_at_source_and_releases_at_target(ex, sent):
    ex._do(A.BenchToBoard(0, 1, 1))
    src = tuple(v * 1000 for v in ex.layout.bench_slot(0))
    dst = tuple(v * 1000 for v in ex.layout.hex_center(1, 1))
    downs = [(x, y) for f, x, y in sent if f & we.MOUSEEVENTF_LEFTDOWN]
    ups = [(x, y) for f, x, y in sent if f & we.MOUSEEVENTF_LEFTUP]
    assert downs == [src]
    assert ups == [dst]


def test_drag_has_intermediate_moves(ex, sent):
    ex._do(A.MoveBoard((1, 1), (4, 7)))
    moves = [(x, y) for f, x, y in sent if f & we.MOUSEEVENTF_MOVE]
    assert len(moves) >= ex.cfg.drag_steps


def test_pick_augment(ex, sent):
    ex._do(A.PickAugment(1))
    assert _click_pairs(sent) == [tuple(v * 1000 for v in ex.layout.augment_options[1])]


def test_wait_does_not_touch_mouse(ex, sent):
    ex._do(A.Wait(0.01))
    assert sent == []


def test_unknown_action_raises(ex):
    with pytest.raises(ValueError):
        ex._do(object())


# ---------------------------------------------------------------- 前台保护

def test_refuses_when_cannot_activate(monkeypatch, sent):
    cfg = ActuatorSettings(dry_run=False, click_delay_ms=0, jitter_px=0, humanize=False,
                           require_foreground=True)
    e = we.WinExecutor(Layout(), SafetyGuard(failsafe_corner=False), cfg)
    monkeypatch.setattr(e, "_window", lambda: type("W", (), {"window_id": 1,
                                                            "to_screen": lambda s, rx, ry: (0, 0)})())
    monkeypatch.setattr("jccbrain.actuator.win_window.is_foreground", lambda hwnd: False)
    monkeypatch.setattr("jccbrain.actuator.win_window.activate_window", lambda hwnd: False)
    with pytest.raises(AbortError):
        e.click((0.5, 0.5))
    assert sent == []


def test_skips_foreground_check_when_disabled(monkeypatch, sent):
    cfg = ActuatorSettings(dry_run=False, click_delay_ms=0, jitter_px=0, humanize=False,
                           require_foreground=False)
    e = we.WinExecutor(Layout(), SafetyGuard(failsafe_corner=False), cfg)
    monkeypatch.setattr(e, "_window", lambda: type("W", (), {"window_id": 1,
                                                            "to_screen": lambda s, rx, ry: (10, 10)})())
    monkeypatch.setattr("jccbrain.actuator.win_window.is_foreground", lambda hwnd: False)
    e.click((0.5, 0.5))
    assert _click_pairs(sent) == [(10, 10)]


def test_missing_window_aborts(sent):
    e = we.WinExecutor(Layout(), SafetyGuard(failsafe_corner=False),
                       ActuatorSettings(dry_run=False, humanize=False))
    e.locator = type("L", (), {"find": lambda self, age=1.0: None})()
    with pytest.raises(AbortError):
        e.click((0.5, 0.5))


# ---------------------------------------------------------------- 急停 / 限速

def test_stop_blocks_actions(ex):
    ex.guard.stop("测试急停")
    with pytest.raises(AbortError):
        ex.execute(A.BuyShop(0))


def test_failsafe_corner_triggers_stop(monkeypatch, sent):
    guard = SafetyGuard(failsafe_corner=True)
    e = we.WinExecutor(Layout(), guard, ActuatorSettings(dry_run=False, click_delay_ms=0, humanize=False))
    monkeypatch.setattr(e, "ensure_foreground", lambda: None)
    monkeypatch.setattr("jccbrain.actuator.window.mouse_location", lambda: (2.0, 2.0))
    with pytest.raises(AbortError):
        e.execute(A.BuyShop(0))
    assert guard.stopped


def test_dry_run_executor_is_default():
    from jccbrain.actuator.executor import DryRunExecutor, create_executor

    ex = create_executor(ActuatorSettings(), Layout(), SafetyGuard())
    assert isinstance(ex, DryRunExecutor)
    assert ex.dry_run


def test_live_executor_is_windows_native():
    from jccbrain.actuator.executor import create_executor

    ex = create_executor(ActuatorSettings(dry_run=False), Layout(), SafetyGuard())
    assert isinstance(ex, we.WinExecutor)
    assert not ex.dry_run


# ---------------------------------------------------------------- 侦察通道

def test_guarded_click_requires_release_on_error(ex, sent, monkeypatch):
    class Guard:
        def begin(self, *a): pass
        def check(self):
            if len(sent) >= 2:
                raise AbortError("中途取消")
        def finish(self, fn): fn()

    with pytest.raises(AbortError):
        ex._do_guarded(A.ClickPoint((0.5, 0.5), "侦察"), Guard())
    downs = [f for f, _x, _y in sent if f & we.MOUSEEVENTF_LEFTDOWN]
    ups = [f for f, _x, _y in sent if f & we.MOUSEEVENTF_LEFTUP]
    assert len(downs) == len(ups) == 1


def test_guarded_rejects_drag(ex):
    class Guard:
        def begin(self, *a): pass
        def check(self): pass
        def finish(self, fn): fn()

    with pytest.raises(AbortError):
        ex._do_guarded(A.BenchToBoard(0, 1, 1), Guard())
