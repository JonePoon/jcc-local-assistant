"""自动上分：把「一局托管」套成「一直排一直打」的外层循环。

原项目的 `AutopilotMode` 只管一局——读到 `Phase.ENDED` 就 return，等人再开一局。
这里补的是外层状态机：

    大厅（点开始）→ 加载/选秀 → 局内托管（委托 AutopilotMode）→ 结算（点再来一局）→ 回到大厅

局内那一段完全复用父类：`super().loop()` 一直跑到对局结束才返回，
所以决策、海克斯暂停、站位这些逻辑一行都不用重写。

局外的三个界面靠模板匹配认（`engine/screens.py`），模板要先用 `jcc calib shot` 从实机抠出来。
没有模板就直接拒绝启动——瞎点会把点击漏到桌面上去。

风控：
- `max_games` 打够就停；
- 连续 `stop_after_losses` 局后四名（5~8 名）就停，防止越打越掉分；
- 任何一局异常都不会终止整个循环，记一条日志继续下一局；
- 全局急停（SafetyGuard）随时生效。
"""
from __future__ import annotations

import logging
import time

from jccbrain.actuator.actions import ClickPoint
from jccbrain.core import paths
from jccbrain.core.models import Phase
from jccbrain.engine.screens import TemplateSet
from jccbrain.modes.autopilot import AutopilotMode
from jccbrain.vision.base import VisionError

log = logging.getLogger(__name__)

LOBBY_TIMEOUT_S = 900.0      # 等「开始」按钮最多 15 分钟（含排队/加载）
RESULT_TIMEOUT_S = 120.0     # 等「再来一局」最多 2 分钟
ENTER_GAME_TIMEOUT_S = 180.0  # 点完开始后等进局最多 3 分钟
LOBBY_POLL_S = 0.5


class AutoPlayMode(AutopilotMode):
    key = "autoplay"
    title = "自动上分"
    acts = True

    def __init__(self, ctx, sink, max_games: int | None = None, stop_after_losses: int = 3,
                 keep_playing: bool = True):
        super().__init__(ctx, sink)
        self.screens = TemplateSet(paths.var_dir() / "templates")
        self.max_games = max_games
        self.stop_after_losses = stop_after_losses
        self.keep_playing = keep_playing
        self.games = 0
        self.losses = 0
        self.placements: list[int] = []
        self._capture = None

    # ---------------------------------------------------------------- 状态
    @property
    def status(self):
        st = dict(super().status)
        st.update({'games': self.games, 'losses': self.losses,
                   'placements': list(self.placements), 'max_games': self.max_games,
                   'templates_ready': self.screens.ready,
                   'templates_missing': self.screens.missing})
        return st

    def preflight(self) -> list[str]:
        problems = list(super().preflight())
        if not self.screens.ready:
            problems.append(
                "缺少屏幕模板：" + "、".join(self.screens.missing)
                + "。先停在对应界面跑 `jcc calib shot` 截图，抠成 var/templates/start.png 和 again.png")
        lay = self.ctx.layout
        if not (lay.board_calibrated or lay.layout_fit):
            problems.append("棋盘四角尚未标定：先跑 `jcc calibrate board`")
        return problems

    # ---------------------------------------------------------------- 取帧
    def _grab(self):
        """局外界面用独立的一路取帧；进局前会关掉，避免和视觉层抢同一个画面源。"""
        from jccbrain.vision.base import create_capture

        if self._capture is None:
            self._capture = create_capture(self.ctx.settings)
        frame, _info = self._capture.grab()
        return frame

    def _drop_capture(self) -> None:
        if self._capture is not None:
            try:
                self._capture.close()
            except Exception:  # noqa: BLE001 - 关不掉也不能影响主循环
                log.debug("关闭局外取帧失败", exc_info=True)
            self._capture = None

    # ---------------------------------------------------------------- 点按钮
    def _click_when(self, name: str, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        announced = False
        while not self.stopped and time.monotonic() < deadline:
            try:
                frame = self._grab()
            except Exception as e:  # noqa: BLE001 - 窗口没开/最小化都会抛
                if not announced:
                    self.sink.on_log(f"等待「{name}」时取帧失败：{e}")
                    announced = True
                self.sleep(LOBBY_POLL_S)
                continue
            hit = self.screens.match(frame, name)
            if hit is None:
                self.sleep(LOBBY_POLL_S)
                continue
            self.sink.on_log(f"识别到「{name}」（相似度 {hit.score:.2f}），点击")
            self.act([ClickPoint(hit.center, f"点击 {name}")])
            return True
        return False

    # ---------------------------------------------------------------- 一局
    def _wait_in_game(self, timeout_s: float) -> bool:
        """点完开始后等视觉层能读出局内状态（加载、选秀、进棋盘都算）。"""
        deadline = time.monotonic() + timeout_s
        while not self.stopped and time.monotonic() < deadline:
            try:
                st = self.ctx.vision.read()
            except VisionError:
                self.sleep(1.0)
                continue
            if st.phase in (Phase.PLANNING, Phase.COMBAT, Phase.AUGMENT, Phase.CAROUSEL, Phase.PVE):
                return True
            self.sleep(0.8)
        return False

    def _record(self, placement: int | None) -> None:
        self.games += 1
        if placement is not None:
            self.placements.append(placement)
            if placement >= 5:
                self.losses += 1
            else:
                self.losses = 0
        self.sink.on_log(
            f"第 {self.games} 局结束：第 {placement or '?'} 名"
            f"（连败 {self.losses}）｜已打 {len(self.placements)} 局，"
            f"平均 {sum(self.placements) / len(self.placements):.2f} 名" if self.placements else
            f"第 {self.games} 局结束：名次未识别")

    # ---------------------------------------------------------------- 主循环
    def loop(self) -> str:
        if not self.screens.ready:
            return ("缺少屏幕模板：" + "、".join(self.screens.missing)
                    + "。先跑 `jcc calib shot` 截图，抠成 var/templates/start.png、again.png")

        self.sink.on_log(
            f"自动上分启动｜最多 {self.max_games or '不限'} 局｜连败 {self.stop_after_losses} 局自动停")
        try:
            while not self.stopped:
                if self.max_games is not None and self.games >= self.max_games:
                    return f"已完成 {self.games} 局，正常结束"
                if self.stop_after_losses > 0 and self.losses >= self.stop_after_losses:
                    return f"连败 {self.losses} 局，已自动停止（防止继续掉分）"

                # 1) 大厅：点开始
                self._drop_capture()
                if not self._click_when("start", LOBBY_TIMEOUT_S):
                    return "等不到大厅「开始」按钮" if not self.stopped else "已停止"

                # 2) 等进局（先放掉局外那路取帧，避免和视觉层抢同一个窗口会话）
                self._drop_capture()
                if not self._wait_in_game(ENTER_GAME_TIMEOUT_S):
                    self.sink.on_log("点完开始后没进局，回到大厅重试")
                    continue

                # 3) 局内托管（父类一直跑到结算）
                try:
                    reason = super().loop()
                except VisionError as e:
                    self.sink.on_log(f"局内视觉中断：{e}，等画面恢复后重试")
                    self.sleep(3.0)
                    continue
                if self.stopped:
                    return "已停止"
                self._record(self.last_placement)
                if not self.keep_playing:
                    return reason

                # 4) 结算：点再来一局
                self._drop_capture()
                if not self._click_when("again", RESULT_TIMEOUT_S):
                    return "等不到结算页「再来一局」按钮"
                self.sleep(1.5)
                # 部分情况下会再弹一次确认
                if self.screens.match(self._grab(), "confirm"):
                    self._click_when("confirm", 10.0)
            return "已停止"
        finally:
            self._drop_capture()
