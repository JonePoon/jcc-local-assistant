"""排位自动上分：大厅/房间 → 对局（拣球·升级·上阵·买卡·海克斯·装备）→ 结算 → 再来一局。

和 `auto_comp.py` 的区别：那个只管对局内，这个带**外循环**，能自己连局。
模式不需要脚本切——进局前把「棱彩音乐盛典·排位」选好，之后「再来一局」会沿用同一模式。

用法：
    PYTHONPATH=src python scripts/ranked_auto.py --comp 145 --minutes 90
    PYTHONPATH=src python scripts/ranked_auto.py --comp 145 --minutes 20 --dry
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import cv2  # noqa: E402

from jccbrain.actuator.executor import create_executor  # noqa: E402
from jccbrain.actuator.layout import Layout  # noqa: E402
from jccbrain.actuator.safety import SafetyGuard  # noqa: E402
from jccbrain.context import AppContext  # noqa: E402
from jccbrain.core import paths  # noqa: E402
from jccbrain.core.models import GameState  # noqa: E402
from jccbrain.core.settings import Settings  # noqa: E402
from jccbrain.engine.screens import TemplateSet  # noqa: E402
from jccbrain.vision.base import create_provider  # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture  # noqa: E402
from orb_grab import find_orbs  # noqa: E402

LOG = Path('var/logs/ranked_auto.log')

# 大厅右下角圆形「开始游戏」（实测 1774×1136：(1647,967)）
LOBBY_START = (0.9284, 0.8512)
# 模式选择：左列「标准排位」+ 右下「开始游戏」
MODE_RANKED = (0.318, 0.588)
MODE_START = (0.900, 0.928)
# 房间里的「开始游戏」（和 MODE_START 基本同位置，留一个更靠左的值兜底）
ROOM_START = (0.870, 0.916)

LEVEL_TARGET = {1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9}

# 选秀转盘上单位出现的几个位置（1774×1136 实拍：外圈带蓝圈的人）
# 挨个点，第一个点中的会把人带走，后面的点空也无害。
# 结果首屏「现在退出」（1774×1136 实测中心 706,1004）
EXIT_NOW = (0.398, 0.884)
# 「对局已找到」弹窗的「接受」按钮（实测中心 884,782）
ACCEPT_MATCH = (0.498, 0.688)
# 「全场最佳」结算页的「下一步」（实测中心 1497,1049）
NEXT_STEP = (0.844, 0.923)

CAROUSEL_SPOTS = [
    (0.497, 0.293),   # 上
    (0.759, 0.270),   # 右上
    (0.759, 0.403),   # 右
    (0.759, 0.530),   # 右下
    (0.497, 0.575),   # 下
    (0.245, 0.530),   # 左下
    (0.245, 0.403),   # 左
    (0.245, 0.270),   # 左上
]


def log(msg: str) -> None:
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


class RankedBot:
    def __init__(self, comp_id: str, dry: bool = False, max_games: int = 99):
        self.ctx = AppContext(Settings.load())
        a = self.ctx.settings.actuator
        self.vision = create_provider(self.ctx.settings.vision, self.ctx.db, a.window_owner,
                                      target=a.target, adb_path=a.adb_path, serial=a.serial)
        self.cap = AdbCapture(adb=a.adb_path or '', serial=a.serial or '')
        self.lay = Layout.android()
        self.exe = create_executor(replace(a, dry_run=False), self.lay, SafetyGuard())
        self.templates = TemplateSet(paths.var_dir() / 'templates')
        self.comp = self.ctx.db.comp(comp_id)
        if not self.comp:
            raise SystemExit(f'阵容 {comp_id} 不存在')
        self.wanted = {h.name for h in self.comp.heroes}
        self.carry = next((h for h in self.comp.heroes if h.is_carry), None)
        self.dry = dry
        self.max_games = max_games
        self.games = 0
        self.bought: dict[str, int] = {}
        self._last_augment_stage = None
        self._last_carousel_stage = None
        self._last_shop_key = None
        self._last_field_stage = None
        log(f'锁定阵容：{self.comp.name}｜主C {self.carry.name if self.carry else "-"}'
            f'｜{len(self.wanted)} 张卡')

    # ---------------------------------------------------------------- 底层动作
    def tap(self, pt) -> None:
        if self.dry:
            log(f'  [演练] 点 {tuple(round(v, 3) for v in pt)}')
            return
        self.exe.tap(pt)

    def drag(self, a, b, ms: int = 420) -> None:
        if self.dry:
            log(f'  [演练] 拖 {tuple(round(v, 3) for v in a)} → {tuple(round(v, 3) for v in b)}')
            return
        self.exe.swipe(a, b, duration_ms=ms)

    def grab(self):
        img, _ = self.cap.grab()
        return img

    # ---------------------------------------------------------------- 界面判定
    def screen(self) -> str:
        """lobby / result / placed（结果首屏）/ ingame / unknown

        `placed` 是「您获得了第八名」那一屏，必须点「现在退出」才能走到「再来一局」。
        它既不是 start 也不是 again，之前被当成 unknown 一直空点。
        """
        try:
            img = self.grab()
        except Exception as e:  # noqa: BLE001
            log(f'取帧失败：{type(e).__name__}: {e}')
            return 'unknown'
        if self.templates.match(img, 'again'):
            return 'result'
        if self._has_exit_now(img):
            return 'placed'
        # 「对局已找到」只在没进局时判；进了局画面里也有青色块会误命中。
        # 对局内的特征是「能读出 stage」——弹窗时 stage 恒为 None。
        if self._has_next_step(img):
            return 'next_step'
        if self._has_accept(img) and not self._in_match_now():
            return 'accept'
        if self.templates.match(img, 'start'):
            return 'lobby'
        # 对局内靠识别器的 phase 判断
        try:
            st = self.vision.read()
        except Exception:  # noqa: BLE001
            return 'unknown'
        phase = st.phase.value if hasattr(st.phase, 'value') else str(st.phase)
        if phase in ('planning', 'combat', 'augment', 'carousel', 'spectate'):
            return 'ingame'
        return 'unknown'

    @staticmethod
    def _has_exit_now(img) -> bool:
        """「现在退出」按钮：左下角一块青色描边矩形（1774×1136 实测 587,965 239×79）。"""
        h, w = img.shape[:2]
        roi = img[int(.83 * h):int(.93 * h), int(.30 * w):int(.50 * w)]
        if not roi.size:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (85, 120, 120), (115, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            _, _, bw, bh, area = stats[i]
            if area >= 800 and bw >= 150 and 40 <= bh <= 110:
                return True
        return False

    def _in_match_now(self) -> bool:
        """能读出回合号就是已经在局内了。读帧失败按「没进局」处理，宁可多点一次接受。"""
        try:
            st = self.vision.read()
        except Exception:  # noqa: BLE001
            return False
        return bool(st.stage)

    @staticmethod
    def _has_next_step(img) -> bool:
        """「全场最佳」结算页：右下角一块青色描边按钮（实测 1497,1049 219×70）。"""
        h, w = img.shape[:2]
        roi = img[int(.85 * h):int(.98 * h), int(.75 * w):int(.99 * w)]
        if not roi.size:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (85, 120, 120), (115, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            _, _, bw, bh, area = stats[i]
            if area >= 1800 and bw >= 180 and 45 <= bh <= 100:
                return True
        return False

    def click_next_step(self) -> None:
        log('「全场最佳」→ 点下一步')
        self.tap(NEXT_STEP)

    @staticmethod
    def _has_accept(img) -> bool:
        """「对局已找到」弹窗的「接受」按钮：屏幕中央偏下一块青色描边（实测 752,752 267×72）。"""
        h, w = img.shape[:2]
        roi = img[int(.63 * h):int(.72 * h), int(.40 * w):int(.60 * w)]
        if not roi.size:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (85, 120, 120), (115, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            _, _, bw, bh, area = stats[i]
            if area >= 900 and bw >= 180 and 40 <= bh <= 110:
                return True
        return False

    def click_accept(self) -> None:
        log('「对局已找到」→ 点接受')
        self.tap(ACCEPT_MATCH)

    def click_exit_now(self) -> None:
        log('结果首屏 → 点「现在退出」')
        self.tap(EXIT_NOW)

    def wait_for(self, target: str, timeout_s: float = 90) -> bool:
        end = time.time() + timeout_s
        while time.time() < end:
            if self.screen() == target:
                return True
            time.sleep(1.5)
        return False

    # ---------------------------------------------------------------- 外循环
    def enter_from_lobby(self) -> bool:
        hit = None
        try:
            hit = self.templates.match(self.grab(), 'start')
        except Exception:  # noqa: BLE001
            return False
        if not hit:
            return False
        log(f'大厅「开始游戏」score={hit.score:.2f} → 点')
        self.tap(hit.center)
        time.sleep(4)
        self.select_ranked()
        return True

    def click_again(self) -> bool:
        try:
            hit = self.templates.match(self.grab(), 'again')
        except Exception:  # noqa: BLE001
            return False
        if not hit:
            return False
        log(f'结算「再来一局」score={hit.score:.2f} → 点')
        self.tap(hit.center)
        self.games += 1
        return True

    def click_room_start(self) -> bool:
        log('点「开始游戏」')
        self.tap(ROOM_START)
        return True

    def select_ranked(self) -> None:
        """模式选择页：左列「标准排位」→ 右下「开始游戏」。"""
        log('模式选择：点「标准排位」')
        self.tap(MODE_RANKED)
        time.sleep(1.0)
        log('模式选择：点「开始游戏」')
        self.tap(MODE_START)
        time.sleep(2.0)

    # ---------------------------------------------------------------- 对局内
    def level_target(self, stage: str | None) -> int:
        if not stage or '-' not in stage:
            return 6
        try:
            chapter = int(stage.split('-')[0])
        except ValueError:
            return 6
        return LEVEL_TARGET.get(chapter, 9)

    def grab_orbs(self, st: GameState) -> None:
        try:
            img = self.grab()
        except Exception:  # noqa: BLE001
            return
        orbs = find_orbs(img)
        for orb in orbs:
            log(f'  {st.stage or "?"} 拣资源球 ({orb["px"][0]},{orb["px"][1]})')
            self.tap((orb['x'], orb['y']))
            time.sleep(0.4)

    def level_up(self, st: GameState) -> None:
        level, gold = st.level or 0, st.gold or 0
        want = self.level_target(st.stage)
        if level <= 0 or level >= want:
            return
        behind = want - level >= 2
        budget = (gold - 10) if not behind else (gold - 4)
        taps = min(budget // 4, 4)
        if taps <= 0:
            return
        log(f'  {st.stage} 金币{gold} 升 {want} 级（当前 {level}）买经验 x{int(taps)}')
        for _ in range(int(taps)):
            self.tap(self.lay.xp_button)
            time.sleep(0.35)

    def field_units(self, st: GameState) -> None:
        if self._last_field_stage == st.stage:
            return
        self._last_field_stage = st.stage
        level = st.level or 5
        seats = self.comp.heroes
        if not seats:
            return
        n = min(9, max(level, 1))
        for i in range(n):
            hero = seats[i % len(seats)]
            row, col = hero.position or (1 + i // 7, 1 + i % 7)
            self.drag(self.lay.bench_slot(i), self.lay.hex_center(row, col))
            time.sleep(0.2)
        log(f'  {st.stage} 上阵 {n} 个（备战→棋盘）')

    def pick_augment(self, st: GameState) -> None:
        """按阵容评分挑海克斯：优先阵容自带的那几个，其次均名。"""
        if not st.augments:
            return
        if self._last_augment_stage == st.stage:
            return
        names = [a.name for a in st.augments]
        try:
            adv = self.ctx.advisor.advise(st, self.comp.id)
            rated = list(getattr(adv, 'augments', []) or [])
        except Exception as e:  # noqa: BLE001
            log(f'  海克斯评分失败：{type(e).__name__}: {e}')
            rated = []
        if rated:
            best = max(rated, key=lambda a: getattr(a, 'score', 0))
            idx = getattr(best, 'index', 0)
            log(f'  {st.stage} 海克斯选第{idx + 1}个 {getattr(best, "name", names[idx])}'
                f'（分 {getattr(best, "score", 0):.2f}，候选 {"/".join(names)}）')
        else:
            idx = 0
            log(f'  {st.stage} 海克斯无评分，默认第1个（候选 {"/".join(names)}）')
        self._last_augment_stage = st.stage
        self.tap(self.lay.augment_options[idx])
        time.sleep(0.8)

    def equip_items(self, st: GameState) -> None:
        """装备给主C：认不出棋子，就按阵容站位表里主C那一格硬给。"""
        if not self.carry or not st.item_bench:
            return
        known = [it for it in st.item_bench if it.get('name') and not str(it.get('name')).startswith('?')]
        if not known or not self.carry.position:
            return
        row, col = self.carry.position
        target = self.lay.hex_center(row, col)
        for entry in known:
            index = entry.get('slot')
            if not isinstance(index, int):
                continue
            log(f'  {st.stage} 上装备 第{index + 1}件 {entry.get("name")} → {self.carry.name}')
            self.drag(self.lay.item_slot(index), target)
            time.sleep(0.45)

    def buy_shop(self, st: GameState) -> None:
        """买阵容卡。同一回合同一格只买一次——商店刷新后格子会变，靠 key 去重。

        重复点同一格会白花钱（点空了什么都不买，或者买了不该买的），
        日志里 3-6「买 第1格 内瑟斯」连打三次就是这么来的。
        """
        key = (st.stage, tuple(st.shop_names))
        if key == self._last_shop_key:
            return
        self._last_shop_key = key
        for i, slot in enumerate(st.shop or []):
            name = getattr(slot, 'name', None) if slot else None
            if name and name in self.wanted:
                log(f'  {st.stage} 买 第{i + 1}格 {name}')
                self.tap(self.lay.shop_slots[i])
                self.bought[name] = self.bought.get(name, 0) + 1
                time.sleep(0.45)

    def handle_carousel(self, st: GameState) -> bool:
        """选秀阶段兜底：识别器给 `phase=unknown` + 商店关着，就是转盘。

        选秀必须抢到人，否则白丢一个单位/装备。转盘上的单位分布在固定几处，
        挨个点一遍，第一个成功的会把我们带走。
        """
        if self._last_carousel_stage == st.stage:
            return True
        self._last_carousel_stage = st.stage
        log(f'  {st.stage or "?"} 判定为选秀阶段 → 抢单位')
        for pt in CAROUSEL_SPOTS:
            self.tap(pt)
            time.sleep(0.7)
        return True

    def play_turn(self, st: GameState) -> None:
        phase = st.phase.value if hasattr(st.phase, 'value') else str(st.phase)
        if phase == 'augment':
            self.pick_augment(st)
            return
        if phase == 'carousel':
            self.handle_carousel(st)
            return
        # 识别器读不出选秀转盘（阶段栏被挡），用「unknown + 商店关」兜底
        if phase == 'unknown' and not st.shop_open:
            self.handle_carousel(st)
            return
        if phase not in ('planning', 'unknown'):
            return
        if not st.shop_open:
            return
        self.grab_orbs(st)
        self.level_up(st)
        self.field_units(st)
        self.equip_items(st)
        self.buy_shop(st)

    # ---------------------------------------------------------------- 主循环
    def run(self, minutes: float) -> dict:
        end = time.time() + minutes * 60
        self.vision.start()
        log('=== 排位自动上分启动 ===')
        last_key = None
        room_clicks = 0
        try:
            while time.time() < end and self.games < self.max_games:
                state = self.screen()
                if state == 'lobby':
                    if not self.enter_from_lobby():
                        time.sleep(2)
                elif state == 'next_step':
                    self.click_next_step()
                    time.sleep(2)
                elif state == 'accept':
                    self.click_accept()
                    time.sleep(1.5)
                elif state == 'placed':
                    self.click_exit_now()
                    time.sleep(2.5)
                elif state == 'result':
                    if not self.click_again():
                        time.sleep(2)
                    else:
                        room_clicks = 0
                elif state == 'ingame':
                    room_clicks = 0
                    try:
                        st = self.vision.read()
                    except Exception as e:  # noqa: BLE001
                        log(f'读帧失败：{type(e).__name__}: {e}')
                        time.sleep(1.5)
                        continue
                    key = (st.stage, st.phase, st.gold, st.level, tuple(st.shop_names))
                    if key == last_key:
                        time.sleep(1.2)
                        continue
                    last_key = key
                    log(f'{st.stage or "?"} {st.phase.value} 金{st.gold} 级{st.level} 血{st.hp}')
                    self.play_turn(st)
                else:
                    # 大厅圆钮 / 模式选择 / 房间 / 匹配倒计时，逐级兜底
                    if room_clicks < 3:
                        log(f'未识别界面，第 {room_clicks + 1} 次尝试推进')
                        self.tap(LOBBY_START)
                        time.sleep(2.5)
                        self.select_ranked()
                        room_clicks += 1
                    else:
                        self.click_room_start()
                        room_clicks += 1
                    time.sleep(3)
        finally:
            self.vision.stop()
            log(f'=== 结束，共 {self.games} 局 ===')
            log(f'买卡记账：{self.bought}')
        return {'games': self.games, 'bought': dict(self.bought)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--comp', default='145', help='锁定的阵容 id')
    ap.add_argument('--minutes', type=float, default=90)
    ap.add_argument('--games', type=int, default=99)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    bot = RankedBot(a.comp, dry=a.dry, max_games=a.games)
    bot.run(a.minutes)
    return 0


if __name__ == '__main__':
    sys.exit(main())
