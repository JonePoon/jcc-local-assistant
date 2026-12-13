"""PC 16:9 坐标布局：几何自洽 + 标定往返。

这些不依赖游戏，纯粹验证「点击坐标算得对不对」。
"""
from __future__ import annotations

import json

import pytest

from jccbrain.actuator.layout import Layout


@pytest.fixture
def lay():
    return Layout.pc_16_9()


def _all_points(lay: Layout) -> list[tuple[float, float]]:
    pts = list(lay.shop_slots) + list(lay.augment_options)
    pts += [lay.refresh_button, lay.xp_button, lay.lock_button, lay.sell_zone,
            (lay.bench_x0, lay.bench_y)]
    pts += [lay.bench_slot(i) for i in range(9)]
    pts += [lay.hex_center(r, c) for r in range(1, 5) for c in range(1, 8)]
    pts += list(lay.board_corners.values())
    return pts


# ---------------------------------------------------------------- 基本形状

def test_profile_name(lay):
    assert lay.profile == "pc_16_9"


def test_shop_has_five_increasing_slots(lay):
    xs = [p[0] for p in lay.shop_slots]
    assert len(xs) == 5
    assert xs == sorted(xs)
    assert all(0 <= x <= 1 for x in xs)


def test_shop_sits_inside_the_vision_shop_region(lay):
    # vision/eye/profiles/pc_16_9.json: shop x 0.287 w 0.535, y 0.950 h 0.044
    for x, y in lay.shop_slots:
        assert 0.287 <= x <= 0.287 + 0.535
        assert 0.950 <= y <= 0.950 + 0.044


def test_augment_cards_are_centred(lay):
    xs = [p[0] for p in lay.augment_options]
    assert len(xs) == 3
    assert xs[0] < xs[1] < xs[2]
    assert xs[1] == pytest.approx(0.5, abs=0.01)


def test_xp_is_above_refresh(lay):
    # 买经验在刷新按钮上方
    assert lay.xp_button[1] < lay.refresh_button[1]


def test_bench_slots_are_evenly_spaced(lay):
    xs = [lay.bench_slot(i)[0] for i in range(9)]
    steps = [b - a for a, b in zip(xs, xs[1:])]
    assert max(steps) - min(steps) < 1e-9
    assert all(s > 0 for s in steps)


def test_every_click_point_is_on_screen(lay):
    for x, y in _all_points(lay):
        assert 0.0 <= x <= 1.0, (x, y)
        assert 0.0 <= y <= 1.0, (x, y)


# ---------------------------------------------------------------- 棋盘

def test_front_row_is_above_back_row(lay):
    assert lay.hex_center(1, 4)[1] < lay.hex_center(4, 4)[1]


def test_columns_go_left_to_right(lay):
    for row in range(1, 5):
        xs = [lay.hex_center(row, c)[0] for c in range(1, 8)]
        assert xs == sorted(xs)


def test_back_row_is_wider_than_front_row(lay):
    """透视：靠近镜头的一排更宽。"""
    front = lay.hex_center(1, 7)[0] - lay.hex_center(1, 1)[0]
    back = lay.hex_center(4, 7)[0] - lay.hex_center(4, 1)[0]
    assert back > front


def test_corners_round_trip_exactly(lay):
    """hex_center 在四角必须原样返回标定值——否则标定完点下去还是歪的。"""
    c = lay.board_corners
    assert lay.hex_center(1, 1) == pytest.approx(c["r1c1"])
    assert lay.hex_center(1, 7) == pytest.approx(c["r1c7"])
    assert lay.hex_center(4, 1) == pytest.approx(c["r4c1"])
    assert lay.hex_center(4, 7) == pytest.approx(c["r4c7"])


def test_every_hex_survives_bar_round_trip(lay):
    """血条坐标 → 格子 → 必须是同一格（视觉层就用这条映射）。"""
    for r in range(1, 5):
        for c in range(1, 8):
            cx, cy = lay.hex_center(r, c)
            assert lay.nearest_hex(cx, cy - lay.bar_to_hex_dy) == (r, c)


def test_hexes_are_distinct(lay):
    pts = {lay.hex_center(r, c) for r in range(1, 5) for c in range(1, 8)}
    assert len(pts) == 28


# ---------------------------------------------------------------- 预设与持久化

def test_for_profile_auto_on_windows():
    import sys

    lay = Layout.for_profile("auto")
    assert lay.profile == ("pc_16_9" if sys.platform == "win32" else "mac_playcover")


def test_for_profile_explicit(lay):
    assert Layout.for_profile("pc_16_9").profile == "pc_16_9"
    assert Layout.for_profile("mac_playcover").profile == "mac_playcover"


def test_saved_profile_wins_over_argument(tmp_path):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps({"profile": "mac_playcover"}), encoding="utf-8")
    lay = Layout.load(path, profile="pc_16_9")
    assert lay.profile == "mac_playcover"


def test_calibrated_corners_survive_save_and_load(tmp_path):
    path = tmp_path / "layout.json"
    lay = Layout.pc_16_9()
    lay.board_corners = {"r1c1": (0.31, 0.40), "r1c7": (0.69, 0.40),
                         "r4c1": (0.28, 0.75), "r4c7": (0.72, 0.75)}
    lay.board_calibrated = True
    lay.save(path)

    again = Layout.load(path)
    assert again.profile == "pc_16_9"
    assert again.board_calibrated is True
    # JSON 存的是 list，读回来必须还原成 tuple 才能参与运算
    assert again.board_corners["r1c1"] == (0.31, 0.40)
    assert again.hex_center(1, 1) == pytest.approx((0.31, 0.40))


def test_corrupt_layout_file_falls_back(tmp_path):
    path = tmp_path / "layout.json"
    path.write_text("{not json", encoding="utf-8")
    lay = Layout.load(path, profile="pc_16_9")
    assert lay.profile == "pc_16_9"
    assert lay.board_calibrated is False


def test_unknown_keys_are_ignored(tmp_path):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps({"profile": "pc_16_9", "nonsense": 1}), encoding="utf-8")
    Layout.load(path)  # 不应抛异常
