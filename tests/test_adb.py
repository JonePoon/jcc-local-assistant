"""安卓模拟器后端：raw 帧解析、坐标映射、动作分发。

全部用假 adb 客户端，不碰真设备。
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

from jccbrain.actuator import actions as A
from jccbrain.actuator.adb_executor import AdbExecutor
from jccbrain.actuator.layout import Layout
from jccbrain.actuator.safety import AbortError, SafetyGuard
from jccbrain.core.settings import ActuatorSettings
from jccbrain.vision.eye import adb_capture as cap_mod
from jccbrain.vision.eye.adb_capture import AdbCapture, _parse_raw

W, H = 1774, 1136


def make_raw(w=W, h=H, header=16, rgb=(10, 20, 30)) -> bytes:
    """造一帧 raw screencap：小端头 + RGBA8888。"""
    head = struct.pack("<III", w, h, 1)
    if header == 16:
        head += struct.pack("<I", 0)
    px = np.zeros((h, w, 4), dtype=np.uint8)
    px[:, :, 0] = rgb[0]
    px[:, :, 1] = rgb[1]
    px[:, :, 2] = rgb[2]
    px[:, :, 3] = 255
    return head + px.tobytes()


# ---------------------------------------------------------------- raw 解析

@pytest.mark.parametrize("header", [12, 16])
def test_parse_raw_accepts_both_headers(header):
    img = _parse_raw(make_raw(header=header))
    assert img.shape == (H, W, 3)
    assert img.dtype == np.uint8


def test_parse_raw_converts_rgba_to_bgr():
    """screencap 给 RGBA，管道要 BGR —— 通道必须倒过来，否则模板和颜色全错。"""
    img = _parse_raw(make_raw(rgb=(10, 20, 30)))
    assert tuple(img[0, 0]) == (30, 20, 10)


def test_parse_raw_rejects_truncated():
    data = make_raw()[:-100]
    with pytest.raises(cap_mod.CaptureError):
        _parse_raw(data)


def test_parse_raw_rejects_absurd_header():
    bad = struct.pack("<III", 99999, 99999, 1) + b"\x00" * 64
    with pytest.raises(cap_mod.CaptureError):
        _parse_raw(bad)


def test_parse_raw_rejects_short_buffer():
    with pytest.raises(cap_mod.CaptureError):
        _parse_raw(b"\x00" * 8)


# ---------------------------------------------------------------- 假设备

class FakeClient:
    def __init__(self, size=(W, H)):
        self.shell_calls: list[str] = []
        self.serial = "fake:0"
        self._size = size

    def ensure_device(self):
        return self.serial

    def screen_size(self):
        return self._size

    def screencap(self, timeout=10.0):
        h, w = self._size[1], self._size[0]
        return np.zeros((h, w, 3), dtype=np.uint8)

    def shell(self, command, timeout=None):
        self.shell_calls.append(command)
        return ""


def make_executor(size=(W, H), **cfg) -> tuple[AdbExecutor, FakeClient]:
    base = dict(dry_run=False, click_delay_ms=0, jitter_px=0, humanize=False,
                target="adb", tap_hold_ms=60)
    base.update(cfg)
    settings = ActuatorSettings(**base)
    ex = AdbExecutor(Layout.android(), SafetyGuard(failsafe_corner=False), settings)
    fake = FakeClient(size)
    ex.client = fake
    return ex, fake


# ---------------------------------------------------------------- 尺寸

def test_size_comes_from_frame_not_wm_size():
    """横屏时 wm size 报竖屏；坐标必须按真实帧算，否则整体错位。"""
    ex, fake = make_executor(size=(W, H))
    fake.screen_size = lambda: (H, W)          # 故意给竖屏
    assert ex.size == (W, H)


def test_capture_size_uses_frame():
    cap = AdbCapture()
    cap.client = FakeClient(size=(W, H))
    cap.client.screen_size = lambda: (H, W)
    assert cap.size == (W, H)


def test_locator_reports_frame_geometry():
    cap = AdbCapture()
    cap.client = FakeClient(size=(W, H))
    info = cap.locator.find()
    assert (info.width, info.height) == (float(W), float(H))
    assert cap.locator.activate() is True       # 设备不需要切前台


# ---------------------------------------------------------------- 坐标映射

def test_px_maps_normalised_to_pixels():
    ex, _ = make_executor()
    assert ex._px((0.0, 0.0)) == (0, 0)
    assert ex._px((1.0, 1.0)) == (W - 1, H - 1)
    assert ex._px((0.5, 0.5)) == (W // 2, H // 2)


def test_px_clamps_outside():
    ex, _ = make_executor()
    assert ex._px((-1.0, -1.0)) == (0, 0)
    assert ex._px((2.0, 2.0)) == (W - 1, H - 1)


# ---------------------------------------------------------------- 动作分发

def test_buy_shop_uses_tap_swipe_at_slot():
    ex, fake = make_executor()
    ex._do(A.BuyShop(1))
    assert len(fake.shell_calls) == 1
    cmd = fake.shell_calls[0]
    assert cmd.startswith("input swipe ")
    x, y = ex._px(ex.layout.shop_slots[1])
    assert cmd == f"input swipe {x} {y} {x} {y} 60"


def test_tap_hold_is_configurable():
    ex, fake = make_executor(tap_hold_ms=120)
    ex._do(A.Reroll())
    assert fake.shell_calls[0].endswith(" 120")


def test_bench_to_board_is_a_swipe_between_two_points():
    ex, fake = make_executor()
    ex._do(A.BenchToBoard(0, 1, 1))
    cmd = fake.shell_calls[0]
    assert cmd.startswith("input swipe ")
    parts = cmd.split()
    x0, y0 = ex._px(ex.layout.bench_slot(0))
    x1, y1 = ex._px(ex.layout.hex_center(1, 1))
    assert parts[2:6] == [str(x0), str(y0), str(x1), str(y1)]
    assert 140 <= int(parts[6]) <= 900


def test_pick_augment():
    ex, fake = make_executor()
    ex._do(A.PickAugment(2))
    x, y = ex._px(ex.layout.augment_options[2])
    assert fake.shell_calls == [f"input swipe {x} {y} {x} {y} 60"]


def test_restore_mouse_is_noop_on_device():
    ex, fake = make_executor()
    ex._do(A.RestoreMouse((10.0, 20.0)))
    assert fake.shell_calls == []


def test_wait_does_not_touch_device():
    ex, fake = make_executor()
    ex._do(A.Wait(0.01))
    assert fake.shell_calls == []


def test_unknown_action_raises():
    ex, _ = make_executor()
    with pytest.raises(ValueError):
        ex._do(object())


def test_stop_blocks_actions():
    ex, fake = make_executor()
    ex.guard.stop("测试急停")
    with pytest.raises(AbortError):
        ex.execute(A.BuyShop(0))
    assert fake.shell_calls == []


# ---------------------------------------------------------------- 侦察通道

def test_guarded_click_sends_one_tap():
    ex, fake = make_executor()

    class Guard:
        def begin(self, *a): pass
        def check(self): pass
        def finish(self, fn): fn()

    ex._do_guarded(A.ClickPoint((0.5, 0.5), "侦察"), Guard())
    assert len(fake.shell_calls) == 1


def test_guarded_rejects_drag():
    ex, _ = make_executor()

    class Guard:
        def begin(self, *a): pass
        def check(self): pass
        def finish(self, fn): fn()

    with pytest.raises(AbortError):
        ex._do_guarded(A.BenchToBoard(0, 1, 1), Guard())


# ---------------------------------------------------------------- 布局

def test_android_layout_uses_original_1774_fit():
    lay = Layout.android()
    assert lay.profile == "android"
    # 棋盘角点沿用原项目 1774×1136 拟合，不能变
    assert lay.board_corners["r1c1"] == (0.3265, 0.405)
    # 商店条是实机重测的：原拟合值 (0.313, 0.90) 会点到相邻卡（末格偏 47px）
    assert lay.shop_slots[0] == (0.3018, 0.9053)


def test_for_profile_auto_prefers_android_when_target_is_adb():
    assert Layout.for_profile("auto", target="adb").profile == "android"


def test_preflight_warns_on_wrong_resolution():
    ex, fake = make_executor(size=(1920, 1080))
    problems = ex.preflight()
    assert any("1774" in p for p in problems)


def test_preflight_accepts_1774():
    ex, _ = make_executor(size=(W, H))
    assert ex.preflight() == []


# ---------------------------------------------------------------- 安卓布局免标定

def test_android_layout_is_marked_as_same_resolution_fit():
    """安卓布局直接沿用 1774×1136 的实测拟合，应标成 layout_fit 而不是「已标定」。"""
    lay = Layout.android()
    assert lay.profile == "android"
    assert lay.layout_fit is True
    assert lay.board_calibrated is False        # 没在本机点过，不能谎称已标定


def test_pc_layout_is_not_marked_as_fit():
    assert Layout.pc_16_9().layout_fit is False
    assert Layout().layout_fit is False


def test_layout_fit_survives_save_and_load(tmp_path):
    path = tmp_path / "layout.json"
    Layout.android().save(path)
    again = Layout.load(path)
    assert again.profile == "android"
    assert again.layout_fit is True


# ---------------------------------------------------------------- 坐标来源（拟合 vs 标定）

def test_android_profile_marks_layout_as_fit():
    """安卓布局用的是原项目在同一分辨率下的实测拟合，不是本机标定。"""
    lay = Layout.android()
    assert lay.profile == "android"
    assert lay.layout_fit is True
    assert lay.board_calibrated is False


def test_pc_and_mac_profiles_are_not_fit():
    assert Layout.pc_16_9().layout_fit is False
    assert Layout.for_profile("mac_playcover").layout_fit is False


def _autoplay_preflight(layout):
    """用最小替身跑真实的 AutoPlayMode.preflight()。"""
    from types import SimpleNamespace

    from jccbrain.modes.autoplay import AutoPlayMode

    mode = AutoPlayMode.__new__(AutoPlayMode)
    mode.ctx = SimpleNamespace(layout=layout,
                               executor=SimpleNamespace(preflight=lambda: []))
    mode.screens = SimpleNamespace(ready=True, missing=[])
    return AutoPlayMode.preflight(mode)


def test_autoplay_accepts_fit_layout_without_calibration():
    """有同分辨率拟合就不用逼用户再点一遍四角。"""
    assert _autoplay_preflight(Layout.android()) == []


def test_autoplay_rejects_uncalibrated_layout():
    problems = _autoplay_preflight(Layout.pc_16_9())
    assert any("棋盘四角尚未标定" in p for p in problems)


def test_autoplay_accepts_hand_calibrated_layout():
    lay = Layout.pc_16_9()
    lay.board_calibrated = True
    assert _autoplay_preflight(lay) == []


def test_autoplay_blocks_without_screen_templates():
    from types import SimpleNamespace

    from jccbrain.modes.autoplay import AutoPlayMode

    mode = AutoPlayMode.__new__(AutoPlayMode)
    mode.ctx = SimpleNamespace(layout=Layout.android(),
                               executor=SimpleNamespace(preflight=lambda: []))
    mode.screens = SimpleNamespace(ready=False, missing=["start", "again"])
    problems = AutoPlayMode.preflight(mode)
    assert any("屏幕模板" in p for p in problems)


def test_cli_print_sink_implements_mode_sink():
    """命令行 sink 必须覆盖模式会调用的全部回调，否则一启动就 AttributeError。"""
    from jccbrain.cli import _PrintSink
    from jccbrain.modes.base import ModeSink

    sink = _PrintSink(False)
    assert isinstance(sink, ModeSink)
    for name in ("on_lock_changed", "on_watch_changed", "on_mode_changed",
                 "on_augments_changed", "on_scout_changed", "on_pc_chat",
                 "on_ai_projection", "on_buy_projection", "scout_toast_capable",
                 "scout_hud_visible"):
        assert callable(getattr(sink, name)), name


# ---------------------------------------------------------------- 装备：识别与执行

def test_item_slot_centres_inside_the_bench_rect():
    """点击用的格心必须落在识别用的矩形里面，否则「认得到但拖不到」。"""
    import numpy as np

    from jccbrain.actuator.layout import Layout
    from jccbrain.vision.eye.items import bench_slots

    lay = Layout.android()
    rects = bench_slots(np.zeros((1136, 1774, 3), np.uint8))
    for i, (x0, y0, x1, y1) in enumerate(rects[:6]):
        cx, cy = lay.item_slot(i)
        px, py = cx * 1774, cy * 1136
        assert x0 <= px <= x1, (i, px, x0, x1)
        assert y0 <= py <= y1, (i, py, y0, y1)


def test_equip_action_describes_board_and_bench():
    from jccbrain.actuator.actions import EquipItem

    assert "棋盘2行3列" in EquipItem(0, row=2, col=3).describe()
    assert "备战席第3格" in EquipItem(1, bench_slot=2).describe()


def test_adb_executor_drags_item_to_hex():
    """装备栏 → 棋盘：起点必须是装备格，终点必须是目标格。"""
    import numpy as np
    import pytest

    pytest.importorskip("cv2")
    from jccbrain.actuator import actions as A
    from jccbrain.actuator.adb_executor import AdbExecutor
    from jccbrain.actuator.layout import Layout
    from jccbrain.actuator.safety import SafetyGuard
    from jccbrain.core.settings import ActuatorSettings

    ex = AdbExecutor(Layout.android(), SafetyGuard(failsafe_corner=False),
                     ActuatorSettings(dry_run=False, humanize=False, click_delay_ms=0))
    ex._size = (1774, 1136)
    sent = []
    ex.client = type("C", (), {"shell": lambda self, cmd, timeout=8: sent.append(cmd),
                               "ensure_device": lambda self: "x"})()
    ex._do(A.EquipItem(1, row=2, col=3))
    assert len(sent) == 1 and sent[0].startswith("input swipe")
    parts = sent[0].split()
    x0, y0 = int(parts[2]), int(parts[3])
    x1, y1 = int(parts[4]), int(parts[5])
    sx, sy = ex.layout.item_slot(1)
    hx, hy = ex.layout.hex_center(2, 3)
    assert abs(x0 - sx * 1774) <= 2 and abs(y0 - sy * 1136) <= 2
    assert abs(x1 - hx * 1774) <= 2 and abs(y1 - hy * 1136) <= 2


def test_planner_prefers_equipping_over_rolling():
    """装备栏有能穿的散件时，规划器应优先上装备而不是刷牌。"""
    from types import SimpleNamespace

    from jccbrain.actuator.actions import EquipItem
    from jccbrain.core.models import GameState
    from jccbrain.engine.planner import AutoPlanner

    state = GameState.from_dict({
        "stage": "3-2", "phase": "planning", "gold": 40, "level": 6, "shop": {"open": True, "slots": [None] * 5},
        "item_bench": [{"slot": 0, "name": "女神之泪", "kind": "基础", "x": 0.038, "y": 0.116}],
        "board": [{"name": "凯南", "star": 1, "x": 0.5, "y": 0.45, "known": True}],
        "bench": [],
    })
    advice = SimpleNamespace(item_plan=[{
        "key": "k", "item": "正义之手", "ready": True, "action": "备料",
        "assets": [{"source": "item_bench", "index": 0, "name": "女神之泪"}],
        "give_to": "凯南", "final_to": "凯南", "current_unit": {"name": "凯南"},
    }], buys=[], sells=[], econ=None, augments=[])
    plan = AutoPlanner(db=None, layout=Layout.android()).plan(state, advice)
    assert len(plan) == 1 and isinstance(plan[0], EquipItem)
    assert plan[0].index == 0


def test_android_shop_slots_sit_on_the_real_cards():
    """安卓商店条实测：格心像素 535/751/966/1181/1397，y=1028。"""
    from jccbrain.actuator.layout import Layout

    lay = Layout.android()
    assert len(lay.shop_slots) == 5
    assert [round(x * 1774) for x, _ in lay.shop_slots] == [535, 751, 966, 1181, 1397]
    assert all(abs(y - 0.9053) < 1e-6 for _, y in lay.shop_slots)
    # 买经验/刷新在卡片左侧同一列，取色块中心：
    #   购买经验 左上(228,943) 174×77 → 中心 (315,982)
    #   刷新     左上(228,1038) 174×77 → 中心 (315,1076)
    # 旧值 (235,1040)/(235,1090) 是两个按钮的**左上角**，而且 1040 落在刷新的上沿，
    # 结果一直花 2 金刷新、买经验从未生效（4-1 时 81 金卡 5 级）。
    assert round(lay.xp_button[0] * 1774) == 315
    assert round(lay.xp_button[1] * 1136) == 982
    assert round(lay.refresh_button[0] * 1774) == 315
    assert round(lay.refresh_button[1] * 1136) == 1076
    assert lay.xp_button[1] < lay.refresh_button[1]   # 经验在上、刷新在下


def test_android_shop_x_differs_from_playcover_default():
    """回归：安卓商店条起点和步长都和 mac_playcover 不同，共用会点到相邻卡。"""
    from jccbrain.actuator.layout import Layout

    android = Layout.android()
    playcover = Layout.for_profile('mac_playcover')
    dx = abs(android.shop_slots[0][0] - playcover.shop_slots[0][0])
    dx_last = abs(android.shop_slots[4][0] - playcover.shop_slots[4][0])
    assert dx * 1774 > 15, dx            # 第一格差 20px
    assert dx_last * 1774 > 40, dx_last  # 最后一格差 47px，够点错卡


# ---------------------------------------------------------------- 商店按钮与资源球

def test_xp_button_is_above_refresh_button():
    """买经验在刷新上面；搞反会把金币全刷掉（4-1 卡 5 级就是这么来的）。"""
    from jccbrain.actuator.layout import Layout
    lay = Layout.android()
    assert lay.xp_button[1] < lay.refresh_button[1], (lay.xp_button, lay.refresh_button)
    # 实测 (315,982)/(315,1076)，容差 3px
    assert abs(lay.xp_button[0] * 1774 - 315) <= 3
    assert abs(lay.xp_button[1] * 1136 - 982) <= 3
    assert abs(lay.refresh_button[0] * 1774 - 315) <= 3
    assert abs(lay.refresh_button[1] * 1136 - 1076) <= 3


def test_platform_buttons_do_not_overlap():
    """两个按钮的点击点至少要隔开一个按钮高度，避免误触。"""
    from jccbrain.actuator.layout import Layout
    lay = Layout.android()
    gap = (lay.refresh_button[1] - lay.xp_button[1]) * 1136
    assert gap >= 70, gap


def test_orb_detector_finds_five_on_reference_frame():
    """4-1 实拍帧有 5 个青色资源球；形态学闭运算会糊掉 3 个，这里锁死数量。"""
    import cv2
    import pytest
    from pathlib import Path
    import sys

    frame = Path(__file__).resolve().parents[1] / 'var/probe/cur2.png'
    if not frame.is_file():
        pytest.skip('缺参考帧')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from orb_grab import find_orbs

    img = cv2.imread(str(frame))
    orbs = find_orbs(img)
    assert len(orbs) == 5, [o['px'] for o in orbs]
    ys = sorted(o['y'] for o in orbs)
    assert all(.2 < y < .6 for y in ys), ys
