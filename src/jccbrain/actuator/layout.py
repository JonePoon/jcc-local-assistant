"""界面坐标布局：所有可点击位置，坐标都是相对游戏窗口的 0~1。

两套基准：
- `mac_playcover`：1774×1136 的 PlayCover 录像拟合（原项目默认值，稀疏样本，前排高度为先验）。
- `pc_16_9`：Windows 官方电脑版，从视觉层的 `vision/eye/profiles/pc_16_9.json` 派生。
  商店/海克斯/刷新经验三处是几何推导，可信；**棋盘四角与备战席是估算，必须标定**。

Windows 上 `WindowInfo` 给的是**客户区**坐标（不含标题栏），取帧也是客户区裁剪，
所以这里的 0~1 直接对应 `to_screen()`，不需要再补标题栏偏移。

标定：`jcc calib layout` 逐个点一遍，写入 var/layout.json，覆盖默认值。
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from jccbrain.core import paths

log = logging.getLogger(__name__)

Point = tuple[float, float]


@dataclass
class Layout:
    profile: str = "mac_playcover"
    shop_slots: list[Point] = field(default_factory=lambda: [(0.313 + i * 0.1252, 0.90) for i in range(5)])
    refresh_button: Point = (0.186, 0.949)
    xp_button: Point = (0.186, 0.867)
    lock_button: Point = (0.855, 0.797)
    sell_zone: Point = (0.56, 0.90)                 # 把单位拖到商店区域即出售
    bench_x0: float = 0.256
    bench_step: float = 0.0617
    bench_y: float = 0.70
    augment_options: list[Point] = field(default_factory=lambda: [(0.279, 0.52), (0.499, 0.52), (0.719, 0.52)])
    # 棋盘四角格（1 行 1 列、1 行 7 列、4 行 1 列、4 行 7 列）的中心，1 行 = 最前排
    board_corners: dict[str, Point] = field(default_factory=lambda: {
        "r1c1": (0.3265, 0.405), "r1c7": (0.6715, 0.405),
        "r4c1": (0.3301, 0.604071428571), "r4c7": (0.7339, 0.604071428571),
    })
    board_row_offset: float = 0.490341753343        # 偶数行错开的列宽比例：正向右，负向左
    bar_to_hex_dy: float = 0.058928571429           # 血条到格中心的估计距离；英雄模型可带来偏差
    board_calibrated: bool = False
    # 坐标来自「和当前分辨率相同的实测拟合」（而不是本机标定）。
    # 安卓模拟器锁 1774×1136 就属于这种：原作者的拟合和我们的设备是同一个尺寸、同一个 app。
    layout_fit: bool = False

    # scout-measure/spectate-sample.jpg（493×277，内容截图）头像中心x=477，y=35..211。
    # 默认按归一化坐标外推；窗口标题栏/画幅差异须用玩家栏两点标定覆盖。
    player_slots: list[Point] = field(default_factory=lambda: [(477 / 493, (35 + i * 176 / 7) / 277) for i in range(8)])
    player_slots_calibrated: bool = False

    # ---------------------------------------------------------------- 预设
    @classmethod
    def pc_16_9(cls) -> "Layout":
        """Windows 官方电脑版（16:9 客户区）。

        几何来源 `vision/eye/profiles/pc_16_9.json`：
        - shop        x 0.287 w 0.535 cols 5，y 0.950 h 0.044 → 格心 y 0.972
        - shop_buttons x 0.199 w 0.089，y 0.850 h 0.127 → 买经验在上、刷新在下
        - augment_cards x 0.165 w 0.670 cols 3，y 0.320 h 0.401 → 格心 y 0.5205
        - arena       x 0.181 w 0.715，y 0.234 h 0.555 → 棋盘四角按 0.21/0.79、0.16/0.84 内缩估算
        棋盘与备战席是估算值，`board_calibrated=False`，实机必须跑 `jcc calib layout`。
        """
        lay = cls(profile="pc_16_9")
        ax, aw = 0.181, 0.715
        ay, ah = 0.234, 0.555
        lay.shop_slots = [(0.287 + (i + 0.5) * 0.107, 0.972) for i in range(5)]
        lay.refresh_button = (0.2435, 0.945)
        lay.xp_button = (0.2435, 0.885)
        lay.lock_button = (0.845, 0.972)
        lay.sell_zone = (0.5545, 0.972)
        lay.bench_x0 = 0.302
        lay.bench_step = 0.0495
        lay.bench_y = 0.836
        lay.augment_options = [(0.165 + (i + 0.5) * (0.670 / 3), 0.5205) for i in range(3)]
        lay.board_corners = {
            "r1c1": (ax + 0.21 * aw, ay + 0.56 * ah),
            "r1c7": (ax + 0.79 * aw, ay + 0.56 * ah),
            "r4c1": (ax + 0.16 * aw, ay + 0.92 * ah),
            "r4c7": (ax + 0.84 * aw, ay + 0.92 * ah),
        }
        lay.bar_to_hex_dy = 0.035
        return lay

    @classmethod
    def android(cls) -> "Layout":
        """安卓模拟器（MuMu 等）。

        关键点：模拟器分辨率设成 **1774×1136**——这正是原项目拟合 `regions.json`
        和默认布局时用的尺寸。所以这里直接用本类的默认值，**不需要重新标定**。
        改分辨率会让识别区域和点击坐标一起偏，`AdbExecutor.preflight()` 会拦下来。

        `layout_fit=True`：坐标是同一分辨率下的实测拟合，可以直接用；
        如果实机发现棋子落点偏，再跑 `jcc calibrate board` 覆盖成 `board_calibrated`。
        """
        lay = cls(profile="android")
        lay.layout_fit = True
        # 商店条实测（1774×1136 实机截帧）：卡片中心 y=0.9053，不是默认的 0.9683。
        # 默认值来自 mac_playcover 的商店矩形（y .950 h .044），安卓这条 UI 整体上移了约 80px，
        # 用默认值点下去会落在卡片下方的空白/边缘，买卡静默失效。
        # 实测：格心 x 从 0.3018 起、步长 0.1214，宽 0.107。
        lay.shop_slots = [(0.3018 + i * 0.1214, 0.9053) for i in range(5)]
        # 按钮实测（1774×1136，绿色=购买经验 / 红色=刷新，取色块中心）：
        #   购买经验 左上(228,943) 174×77 → 中心 (315,982) = (0.1776, 0.8640)
        #   刷新     左上(228,1038) 174×77 → 中心 (315,1076) = (0.1776, 0.9476)
        # 旧值 (0.1325,0.9155/0.9595) 两个 y 都落在「刷新」上 → 一直花 2 金刷新，
        # 4-1 时 81 金卡 5 级（买经验要 4 金，金币每次只掉 2 就是证据）。
        lay.refresh_button = (0.1776, 0.9476)
        lay.xp_button = (0.1776, 0.8640)
        lay.lock_button = (0.8530, 0.9053)
        lay.sell_zone = (0.5446, 0.9053)
        # 备战席实测（1774×1136，2× 放大数格子边界）：
        #   第一格中心 x≈457、格距≈85、纵向单位中心 y≈778。
        # 旧值 (0.302, 0.0495, 0.836) = (536, 88, 950) —— x 偏右 79px、y 偏下 172px，
        # 所以 `vision read` 的 bench 恒为空，棋子也拖不出来。
        lay.bench_x0 = 457 / 1774
        lay.bench_step = 85 / 1774
        lay.bench_y = 778 / 1136
        return lay

    @classmethod
    def for_profile(cls, profile: str = "auto", target: str = "auto") -> "Layout":
        """按设置挑基准布局。

        auto：目标走 adb（安卓模拟器）→ android；否则 Windows → pc_16_9，其他 → mac_playcover。
        """
        if profile == "auto":
            import sys

            if target == "adb":
                profile = "android"
            elif sys.platform == "win32":
                profile = "pc_16_9"
            else:
                profile = "mac_playcover"
        if profile == "pc_16_9":
            return cls.pc_16_9()
        if profile == "android":
            return cls.android()
        return cls(profile="mac_playcover")


    # 装备栏：左侧竖排，第一件在 y≈0.14，间距≈0.06（实测 1774×1136 下）
    item_x: float = 0.0382          # 格子中心 x（左上 0.01015 + 半格 0.02817）
    item_y0: float = 0.1162         # 第一格中心 y（左上 0.08803 + 半格 0.02817）
    item_step: float = 0.06514

    # ---------------------------------------------------------------- 坐标
    def item_slot(self, index: int) -> Point:
        """装备栏第 index 件的中心。"""
        return (self.item_x, self.item_y0 + index * self.item_step)

    def bench_slot(self, slot: int) -> Point:
        return (self.bench_x0 + slot * self.bench_step, self.bench_y)

    def hex_center(self, row: int, col: int) -> Point:
        """棋盘 row(1~4) 行 col(1~7) 列的格中心。四角双线性插值 + 六边形交错。"""
        c = self.board_corners
        # 六边形交错：偶数行按有符号 offset 错位。第 4 行两角为实际位置，先去错位再插值
        off4 = self.board_row_offset * (c["r4c7"][0] - c["r4c1"][0]) / 6
        r4c1 = (c["r4c1"][0] - off4, c["r4c1"][1])
        r4c7 = (c["r4c7"][0] - off4, c["r4c7"][1])
        t = (row - 1) / 3
        left = _lerp(c["r1c1"], r4c1, t)
        right = _lerp(c["r1c7"], r4c7, t)
        step = (right[0] - left[0]) / 6
        shift = self.board_row_offset * step if row % 2 == 0 else 0.0
        s = (col - 1) / 6
        x = left[0] + (right[0] - left[0]) * s + shift
        y = left[1] + (right[1] - left[1]) * s
        return (x, y)

    def all_hexes(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(1, 5) for c in range(1, 8)]

    def nearest_hex(self, bar_x: float, bar_y: float) -> tuple[int, int]:
        """game-eye 给的棋盘单位血条坐标 → 所在格。"""
        x, y = bar_x, bar_y + self.bar_to_hex_dy
        return min(self.all_hexes(), key=lambda rc: _dist2(self.hex_center(*rc), (x, y)))

    def free_hex(self, occupied: set[tuple[int, int]], prefer: tuple[int, int] | None = None,
                 back: bool = False) -> tuple[int, int] | None:
        """找空格：优先阵容推荐位，否则近战从前排、远程从后排，居中优先。"""
        if prefer and prefer not in occupied and 1 <= prefer[0] <= 4 and 1 <= prefer[1] <= 7:
            return prefer
        rows = [4, 3, 2, 1] if back else [1, 2, 3, 4]
        cols = [4, 3, 5, 2, 6, 1, 7]
        for r in rows:
            for c in cols:
                if (r, c) not in occupied:
                    return (r, c)
        return None

    # ---------------------------------------------------------------- 持久化
    @classmethod
    def load(cls, path: Path | None = None, profile: str = "auto", target: str = "auto") -> "Layout":
        """基准布局 + var/layout.json 覆盖。

        layout.json 里存了 `profile` 时以它为准（标定时写进去的），否则用传入的 profile。
        这样「换到另一台机器」只要删掉 layout.json 就回到自动选择。
        """
        path = path or paths.var_dir() / "layout.json"
        saved_profile = None
        if path.exists():
            try:
                saved_profile = json.loads(path.read_text(encoding="utf-8")).get("profile")
            except (OSError, ValueError):
                saved_profile = None
        lay = cls.for_profile(saved_profile or profile, target)
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    if hasattr(lay, k):
                        setattr(lay, k, _tuplify(v))
            except (OSError, ValueError) as e:
                log.warning("layout.json 读取失败，使用默认布局：%s", e)
        return lay

    def save(self, path: Path | None = None) -> None:
        path = path or paths.var_dir() / "layout.json"
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def _lerp(a: Point, b: Point, t: float) -> Point:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _dist2(a: Point, b: Point) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _tuplify(v):
    if isinstance(v, list):
        if len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            return (float(v[0]), float(v[1]))
        return [_tuplify(x) for x in v]
    if isinstance(v, dict):
        return {k: _tuplify(x) for k, x in v.items()}
    return v
