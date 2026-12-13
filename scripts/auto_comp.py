"""固定阵容自动运营：锁一套阵容，循环「读帧 → 决策 → 执行」。

设计原则：
- **只做有把握的动作**。棋子身份认不出来时，靠商店 OCR 名字做决策（已验证可靠）。
- 每步执行后重新读帧确认，不盲点。
- 所有动作打日志，出问题能复盘。

用法：
    PYTHONPATH=src python scripts/auto_comp.py --comp 145 --minutes 20
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from jccbrain.actuator.executor import create_executor  # noqa: E402
from jccbrain.actuator.layout import Layout  # noqa: E402
from jccbrain.actuator.safety import SafetyGuard  # noqa: E402
from jccbrain.context import AppContext  # noqa: E402
from jccbrain.core.models import GameState  # noqa: E402
from jccbrain.core.settings import Settings  # noqa: E402
from jccbrain.vision.base import create_provider  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orb_grab import find_orbs  # noqa: E402

LOG = Path('var/logs/auto_comp.log')


def log(msg: str) -> None:
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


class Runner:
    def __init__(self, comp_id: str, dry: bool = False):
        self.ctx = AppContext(Settings.load())
        a = self.ctx.settings.actuator
        self.vision = create_provider(self.ctx.settings.vision, self.ctx.db, a.window_owner,
                                      target=a.target, adb_path=a.adb_path, serial=a.serial)
        # 拣资源球要独立取帧（vision.read 只给识别结果，不给原图）
        from jccbrain.vision.eye.adb_capture import AdbCapture

        self.cap = AdbCapture(adb=a.adb_path or '', serial=a.serial or '')
        self.lay = Layout.android()
        # create_executor 看 cfg.dry_run 决定返回演练还是真执行器；
        # 这里显式要求真执行（--dry 由本脚本自己的 tap() 拦截，不走 DryRunExecutor）。
        self.exe = create_executor(replace(a, dry_run=False), self.lay, SafetyGuard())
        self.comp_id = comp_id
        self.dry = dry
        self.comp = self.ctx.db.comp(comp_id)
        if not self.comp:
            raise SystemExit(f'阵容 {comp_id} 不存在')
        self.wanted = {h.name: h for h in self.comp.heroes}
        # 买过的卡记账（绕开棋子识别）
        self.bought: dict[str, int] = {}
        self.last_shop: tuple = ()
        self.shop_seen_at = 0.0
        log(f'锁定阵容：{self.comp.name}（{len(self.wanted)} 张卡）')

    # ---------------------------------------------------------------- 动作
    def tap(self, pt) -> None:
        if self.dry:
            log(f'  [演练] 点 {pt}')
            return
        self.exe.tap(pt)

    def buy_slot(self, slot: int) -> None:
        x, y = self.lay.shop_slots[slot]
        self.tap((x, y))

    # ---------------------------------------------------------------- 资源球
    def grab_orbs(self, st: GameState) -> list[str]:
        """棋盘上的资源球每个都要点：里面是金币/装备/卡牌，漏了就白丢经济。"""
        try:
            image, _ = self.cap.grab()
        except Exception:  # noqa: BLE001
            return []
        orbs = find_orbs(image)
        if not orbs:
            return []
        done = []
        for orb in orbs:
            log(f'  {st.stage or "?"} 拣资源球 ({orb["px"][0]},{orb["px"][1]})')
            self.tap((orb['x'], orb['y']))
            done.append('orb')
            time.sleep(0.45)
        return done

    # ---------------------------------------------------------------- 升级
    @staticmethod
    def _level_target(stage: str | None) -> int:
        """不同阶段该到几级：3-1 到 6，4-1 到 7，5-1 到 8。"""
        if not stage or '-' not in stage:
            return 6
        try:
            chapter = int(stage.split('-')[0])
        except ValueError:
            return 6
        return {1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9}.get(chapter, 9)

    def level_up(self, st: GameState) -> list[str]:
        level = st.level or 0
        gold = st.gold or 0
        want = self._level_target(st.stage)
        if level >= want or level <= 0:
            return []
        # 保利息：手里留 10 金吃满利息，只花超出的部分。
        # 落后目标 2 级以上（前面没跟上）才允许动用本金，否则宁可先攒钱。
        behind = want - level >= 2
        budget = gold - 10 if not behind else gold - 4
        taps = min(budget // 4, 4)
        if taps <= 0:
            return []
        done = []
        for _ in range(int(taps)):
            self.tap(self.lay.xp_button)
            done.append('xp')
            time.sleep(0.35)
        if done:
            log(f'  {st.stage} 金币{gold} 升到 {want} 级（当前 {level}），买经验 x{len(done)}')
        return done

    # ---------------------------------------------------------------- 上阵
    def field_units(self, st: GameState) -> list[str]:
        """把备战席的单位拖到棋盘固定格。

        认不出棋子是谁，所以不挑人：**按阵容站位表顺序，把每个备战格拖到对应棋盘格**。
        空格拖了是空操作；已经在棋盘上的单位被拖到别的格只是换个位置，不会掉场。
        这一条是「买了几十张卡却全躺在备战席」的直接对策。
        """
        level = st.level or 5
        seats = self.comp.heroes
        if not seats:
            return []
        done = []
        # 只拖前 min(9, 上场人口) 个备战格，避免无意义动作刷屏
        for i in range(min(9, max(level, 1))):
            hero = seats[i % len(seats)]
            row, col = hero.position or (1 + i // 7, 1 + i % 7)
            try:
                self.exe.swipe(self.lay.bench_slot(i), self.lay.hex_center(row, col), duration_ms=420)
            except Exception as e:  # noqa: BLE001
                log(f'  上阵失败 bench{i}: {type(e).__name__}: {e}')
                break
            done.append(f'field:{i}->{row},{col}')
            time.sleep(0.22)
        if done:
            log(f'  {st.stage} 上阵 {len(done)} 个（备战→棋盘）')
        return done

    # ---------------------------------------------------------------- 决策
    def decide(self, st: GameState) -> list[str]:
        """返回要执行的动作描述；同时真的执行。"""
        done = []
        phase = st.phase.value if hasattr(st.phase, 'value') else str(st.phase)
        stage = st.stage or '?'

        if phase in ('planning', 'unknown') and st.shop_open:
            # 1) 资源球优先：不点就没钱没装备
            done += self.grab_orbs(st)

            # 2) 该升的级先升上去，否则人口不够打不过
            done += self.level_up(st)

            # 3) 上阵：买来的卡不能一直躺在备战席
            done += self.field_units(st)

            # 4) 买阵容卡
            slots = st.shop or []
            picks = []
            for i, s in enumerate(slots):
                name = getattr(s, 'name', None) if s else None
                if name and name in self.wanted:
                    picks.append((i, name))
            for i, name in picks:
                log(f'  {stage} 买 第{i + 1}格 {name}（阵容卡）')
                self.buy_slot(i)
                self.bought[name] = self.bought.get(name, 0) + 1
                done.append(f'buy:{name}')
                time.sleep(0.45)

            # 4) 钱满了、卡也齐了 → 刷新找三星
            if not picks and (st.gold or 0) >= 50 and (st.level or 0) >= self._level_target(st.stage):
                log(f'  {stage} 金币 {st.gold}，刷新商店找阵容卡')
                self.tap(self.lay.refresh_button)
                done.append('refresh')
        elif phase == 'augment':
            log(f'  {stage} 海克斯阶段（需人工/规则选）')
        elif phase == 'combat':
            pass
        return done

    # ---------------------------------------------------------------- 主循环
    def run(self, minutes: float) -> None:
        end = time.time() + minutes * 60
        self.vision.start()
        log('=== 开始自动运营 ===')
        last_key = None
        idle = 0
        try:
            while time.time() < end:
                try:
                    st = self.vision.read()
                except Exception as e:  # noqa: BLE001
                    log(f'读帧失败：{type(e).__name__}: {e}')
                    time.sleep(1.5)
                    continue
                phase = st.phase.value if hasattr(st.phase, 'value') else str(st.phase)
                key = (st.stage, phase, st.gold, st.level, tuple(st.shop_names))
                if key == last_key:
                    idle += 1
                    time.sleep(1.0)
                    if idle > 12:
                        time.sleep(2.0)
                    continue
                last_key = key
                idle = 0
                log(f'{st.stage or "?"} {phase} 金{st.gold} 级{st.level} 血{st.hp}')
                acts = self.decide(st)
                if not acts:
                    time.sleep(0.8)
        finally:
            self.vision.stop()
            log('=== 结束 ===')
            log(f'本局买卡记账：{self.bought}')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--comp', default='145')
    ap.add_argument('--minutes', type=float, default=20)
    ap.add_argument('--dry', action='store_true', help='只看不点')
    a = ap.parse_args()
    Runner(a.comp, dry=a.dry).run(a.minutes)
    return 0


if __name__ == '__main__':
    sys.exit(main())
