"""自动上分的外层状态机：大厅 → 一局托管 → 结算 → 再来一局。

用假视觉 + 假屏幕模板 + 演练执行器，全程不碰系统输入。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import make_state
from jccbrain.actuator.actions import ClickPoint
from jccbrain.actuator.layout import Layout
from jccbrain.core.models import GameState, Phase
from jccbrain.engine.screens import Hit, TemplateSet
from jccbrain.modes.autoplay import AutoPlayMode
from jccbrain.modes.base import ModeSink
from test_autoroll import FakeCtx, ScriptedVision


def state(phase="planning", *, placement=None, **kw):
    return GameState.from_dict(make_state(
        phase=phase, gold=50, level=5, viewing={"slot": 0},
        players=[{"name": "me", "hp": 90, "self": True, "slot": 0}],
        shop={"open": True}, placement=placement, **kw))


class FakeScreens:
    """按名字直接返回命中，不真的做模板匹配。"""

    ready = True
    missing: list[str] = []

    def __init__(self, hits: dict[str, Hit]):
        self.hits = hits
        self.calls: list[str] = []

    def match(self, frame, name):
        self.calls.append(name)
        return self.hits.get(name)

    def best(self, frame):
        return next(iter(self.hits.values()), None)


def build(db, rules, monkeypatch, frames, *, max_games=1, stop_after_losses=0,
          hits=None, screens=None, in_game=True):
    vision = ScriptedVision(frames)
    ctx = FakeCtx(db, rules, vision)
    ctx.layout = Layout()
    ctx.game_watch_ids, ctx.game_lock_id, ctx.game_augments = [], "", []
    ctx.effective_lock_id = lambda: None
    ctx.enabled_comp = lambda key: None
    ctx.advisor = SimpleNamespace(advise=lambda *a, **k: SimpleNamespace(headline="fake", target=None),
                                  resolve_augment=lambda name: name)
    ctx.planner = SimpleNamespace(plan=lambda st, adv: [])

    # sleep 被置空后真实时钟还在走，把超时压到毫秒级，否则等按钮的循环会空转 15 分钟
    from jccbrain.modes import autoplay as _mod

    monkeypatch.setattr(_mod, "LOBBY_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_mod, "RESULT_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_mod, "ENTER_GAME_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_mod, "LOBBY_POLL_S", 0.0)

    mode = AutoPlayMode(ctx, ModeSink(), max_games=max_games, stop_after_losses=stop_after_losses)
    mode.screens = screens or FakeScreens(hits or {
        "start": Hit("start", 0.95, (0.5, 0.9)),
        "again": Hit("again", 0.93, (0.5, 0.8)),
    })
    monkeypatch.setattr(mode, "sleep", lambda s: None)
    monkeypatch.setattr(mode, "_grab", lambda: np.zeros((720, 1280, 3), dtype=np.uint8))
    monkeypatch.setattr(mode, "_drop_capture", lambda: None)
    monkeypatch.setattr(mode, "_wait_in_game", lambda timeout_s: in_game)
    return mode, ctx


def clicked(mode):
    return [a.point for a in mode.ctx.executor.history if isinstance(a, ClickPoint)]


# ---------------------------------------------------------------- 拒绝启动

def test_refuses_without_templates(db, rules, monkeypatch, tmp_path):
    mode, ctx = build(db, rules, monkeypatch, [state()],
                      screens=TemplateSet(tmp_path / "empty"))
    reason = mode.loop()
    assert "缺少屏幕模板" in reason
    assert ctx.executor.history == []


def test_preflight_reports_missing_templates(db, rules, monkeypatch, tmp_path):
    mode, _ = build(db, rules, monkeypatch, [state()], screens=TemplateSet(tmp_path / "empty"))
    problems = mode.preflight()
    assert any("屏幕模板" in p for p in problems)


# ---------------------------------------------------------------- 正常一局

def test_one_game_cycle_clicks_start_then_again(db, rules, monkeypatch):
    mode, ctx = build(db, rules, monkeypatch, [state(), state("ended", placement=2)], max_games=1)
    reason = mode.loop()

    assert "已完成 1 局" in reason
    assert clicked(mode) == [(0.5, 0.9), (0.5, 0.8)]      # 先「开始」，再「再来一局」
    assert mode.games == 1
    assert mode.placements == [2]
    assert mode.losses == 0


def test_loss_is_counted_from_fifth_place(db, rules, monkeypatch):
    mode, _ = build(db, rules, monkeypatch, [state(), state("ended", placement=5)], max_games=1)
    mode.loop()
    assert mode.losses == 1


def test_top4_does_not_count_as_loss(db, rules, monkeypatch):
    mode, _ = build(db, rules, monkeypatch, [state(), state("ended", placement=4)], max_games=1)
    mode.loop()
    assert mode.losses == 0


def test_stops_after_consecutive_losses(db, rules, monkeypatch):
    """连败到线就停，不再点开始。"""
    mode, _ = build(db, rules, monkeypatch,
                    [state(), state("ended", placement=8)] * 4,
                    max_games=None, stop_after_losses=1)
    reason = mode.loop()
    assert "连败" in reason
    assert mode.games == 1
    assert mode.losses == 1


def test_two_games_when_allowed(db, rules, monkeypatch):
    mode, _ = build(db, rules, monkeypatch,
                    [state(), state("ended", placement=1)] * 2, max_games=2)
    reason = mode.loop()
    assert "已完成 2 局" in reason
    assert mode.games == 2
    assert clicked(mode) == [(0.5, 0.9), (0.5, 0.8)] * 2


# ---------------------------------------------------------------- 异常路径

def test_gives_up_when_never_enters_game(db, rules, monkeypatch):
    """点了开始但一直没进局，不能无限点下去。"""
    mode, _ = build(db, rules, monkeypatch, [state()], max_games=1, in_game=False)
    mode.screens = FakeScreens({"start": Hit("start", 0.95, (0.5, 0.9))})
    # 只允许一次「点开始 → 等进局失败」，第二次就让它等不到开始按钮
    calls = {"n": 0}

    def grab():
        calls["n"] += 1
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    monkeypatch.setattr(mode, "_grab", grab)
    seen = []

    def match(frame, name):
        seen.append(name)
        if name == "start" and seen.count("start") == 1:
            return Hit("start", 0.95, (0.5, 0.9))
        return None

    mode.screens = SimpleNamespace(ready=True, missing=[], match=match)
    reason = mode.loop()
    assert "等不到大厅" in reason
    assert mode.games == 0


def test_vision_error_mid_game_retries(db, rules, monkeypatch):
    """局内视觉中断不应终止整个循环。"""
    mode, ctx = build(db, rules, monkeypatch, [state(), state("ended", placement=3)], max_games=1)
    real = ctx.vision.read
    thrown = {"done": False}

    def flaky(fresh=True):
        if not thrown["done"]:
            thrown["done"] = True
            from jccbrain.vision.base import VisionError
            raise VisionError("画面丢了")
        return real(fresh)

    monkeypatch.setattr(ctx.vision, "read", flaky)
    reason = mode.loop()
    assert "已完成 1 局" in reason
    assert mode.games == 1


# ---------------------------------------------------------------- 状态

def test_status_exposes_progress(db, rules, monkeypatch):
    mode, _ = build(db, rules, monkeypatch, [state(), state("ended", placement=1)], max_games=1)
    mode.loop()
    st = mode.status
    assert st["games"] == 1 and st["placements"] == [1]
    assert st["templates_ready"] is True


# ---------------------------------------------------------------- 模板匹配本身

def test_template_set_detects_and_locates():
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    tpl = np.full((30, 60, 3), 200, dtype=np.uint8)
    cv2.rectangle(tpl, (0, 0), (59, 29), (255, 255, 255), 2)
    cv2.circle(tpl, (30, 15), 8, (0, 0, 255), -1)
    frame[100:130, 200:260] = tpl

    ts = TemplateSet.__new__(TemplateSet)
    ts.directory, ts.threshold = None, 0.86
    ts._ref_width = float(frame.shape[1])      # 模板就是在这个宽度下抠的
    ts._templates = {"start": tpl}
    hit = ts.match(frame, "start")
    assert hit is not None and hit.score > 0.95
    assert hit.center[0] == pytest.approx(230 / 320, abs=0.01)
    assert hit.center[1] == pytest.approx(115 / 200, abs=0.01)


def test_template_set_returns_none_on_blank_frame():
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    tpl = np.full((30, 60, 3), 200, dtype=np.uint8)
    ts = TemplateSet.__new__(TemplateSet)
    ts.directory, ts.threshold = None, 0.86
    ts._ref_width = float(frame.shape[1])
    ts._templates = {"start": tpl}
    assert ts.match(frame, "start") is None


def test_template_set_rejects_oversized_template():
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    tpl = np.zeros((100, 100, 3), dtype=np.uint8)
    ts = TemplateSet.__new__(TemplateSet)
    ts.directory, ts.threshold = None, 0.86
    ts._ref_width = float(frame.shape[1])
    ts._templates = {"start": tpl}
    assert ts.match(frame, "start") is None


def test_template_scales_by_reference_window_width():
    """模板在 640 宽时抠的，现在窗口 1280 宽 → 按 2 倍放大后再匹配。"""
    cv2 = pytest.importorskip("cv2")
    tpl = np.full((20, 40, 3), 30, dtype=np.uint8)
    cv2.rectangle(tpl, (0, 0), (39, 19), (255, 255, 255), 2)
    cv2.line(tpl, (0, 10), (39, 10), (0, 255, 0), 2)

    big = cv2.resize(tpl, (80, 40), interpolation=cv2.INTER_LINEAR)
    frame = np.zeros((300, 1280, 3), dtype=np.uint8)
    frame[150:190, 500:580] = big

    ts = TemplateSet.__new__(TemplateSet)
    ts.directory, ts.threshold = None, 0.80
    ts._ref_width = 640.0
    ts._templates = {"start": tpl}
    hit = ts.match(frame, "start")
    assert hit is not None, "窗口放大一倍后应仍能认出模板"
    assert hit.center[0] == pytest.approx(540 / 1280, abs=0.01)
    assert hit.center[1] == pytest.approx(170 / 300, abs=0.01)


def test_uniform_template_is_rejected():
    """纯色模板在归一化互相关下会给出 1.0 的假命中，必须拒绝。"""
    cv2 = pytest.importorskip("cv2")
    ts = TemplateSet.__new__(TemplateSet)
    ts.directory, ts.threshold = None, 0.86
    ts._ref_width = 0.0
    ts._templates = {"start": np.full((20, 40, 3), 200, dtype=np.uint8)}
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    assert ts.match(frame, "start") is None


def test_template_set_ready_needs_both_buttons():
    ts = TemplateSet.__new__(TemplateSet)
    ts.directory, ts.threshold = None, 0.86
    ts._templates = {"start": np.zeros((4, 4, 3), dtype=np.uint8)}
    assert ts.ready is False
    assert ts.missing == ["again"]
    ts._templates["again"] = np.zeros((4, 4, 3), dtype=np.uint8)
    assert ts.ready is True
