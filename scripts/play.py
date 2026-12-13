"""自己打一局：读画面 → 出建议 → 执行动作 → 再读，直到对局结束。

和 `jcc autopilot` 的区别：
- 直接走 ADB，不依赖大厅/结算模板（局内接管用）
- 每轮打印完整决策理由，方便盯着看
- 默认 **演练**，加 `--live` 才真的点

    .venv\\Scripts\\python.exe scripts/play.py --live --minutes 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jccbrain.actuator import actions as A                    # noqa: E402
from jccbrain.actuator.adb_executor import AdbExecutor        # noqa: E402
from jccbrain.actuator.layout import Layout                   # noqa: E402
from jccbrain.actuator.safety import AbortError, SafetyGuard  # noqa: E402
from jccbrain.core.models import Phase                        # noqa: E402
from jccbrain.core.settings import Settings                   # noqa: E402
from jccbrain.engine.planner import AutoPlanner               # noqa: E402
from jccbrain.vision.base import create_provider              # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture        # noqa: E402
from jccbrain.context import AppContext                       # noqa: E402


class _Sink:
    """只打印，不做别的。"""

    def on_state(self, s): ...
    def on_advice(self, a): ...
    def on_ai_projection(self, p): ...
    def on_buy_projection(self, p): ...
    def on_lock_changed(self): ...
    def on_watch_changed(self): ...
    def on_augments_changed(self): ...
    def on_scout_changed(self): ...
    def on_pc_chat(self, c): ...
    def on_mode_changed(self): ...
    def scout_toast_capable(self): return False
    def scout_hud_visible(self, w=None): return False
    def on_action(self, a, real): print(f"  {'▶' if real else '▷'} {a.describe()}", flush=True)
    def on_log(self, t): print(f"  {t}", flush=True)
    def on_finished(self, m, r): print(f"[{m}] {r}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="真的操作（否则只打印计划）")
    ap.add_argument("--minutes", type=float, default=40, help="最多跑多久")
    ap.add_argument("--interval", type=float, default=1.2, help="每轮间隔秒")
    ap.add_argument("--max-actions", type=int, default=4, help="每轮最多执行几个动作")
    args = ap.parse_args()

    settings = Settings.load()
    ctx = AppContext(settings)
    layout = Layout.load()
    guard = SafetyGuard(failsafe_corner=False, max_actions_per_sec=8)
    cfg = settings.actuator
    cfg.dry_run = not args.live
    cfg.target = "adb"
    ex = AdbExecutor(layout, guard, cfg) if args.live else None
    planner = AutoPlanner(ctx.db, layout)
    sink = _Sink()

    # 建议链需要 Mode 的那些状态机；这里直接用 advisor，绕过 Mode
    advisor = ctx.advisor
    vision = create_provider(settings.vision, ctx.db, cfg.window_owner,
                             target="adb", adb_path=cfg.adb_path, serial=cfg.serial)
    vision.start()

    print(f"目标={'真实操作' if args.live else '演练'}  布局={layout.profile}  "
          f"赛季={ctx.db.season_id}", flush=True)

    deadline = time.monotonic() + args.minutes * 60
    from jccbrain.engine.tracker import CompTracker
    from jccbrain.engine.shopstats import ShopStats

    tracker = CompTracker()
    shop_stats = ShopStats()
    games = 0
    last_stage = None
    last_sig = None
    repeats = 0
    try:
        while time.monotonic() < deadline:
            t0 = time.monotonic()
            try:
                st = vision.read()
            except Exception as e:                        # noqa: BLE001
                print(f"读帧失败：{e}", flush=True)
                time.sleep(2)
                continue

            if st.phase == Phase.ENDED:
                print(f"对局结束：第 {st.placement or '?'} 名", flush=True)
                games += 1
                break

            tag = ""
            if st.stage != last_stage:
                tag = f"   <-- {last_stage} → {st.stage}"
                last_stage = st.stage

            shop_stats.update(st)
            adv = advisor.advise(st, ctx.effective_lock_id(), ctx.extra_taken,
                                 tracker=tracker, watch_ids=[], shop_stats=shop_stats,
                                 augments_taken=[])
            plan = planner.plan(st, adv)
            head = f"[{st.stage} {st.phase.value}] 金{st.gold} 级{st.level} 血{st.hp}{tag}"
            print(head, flush=True)
            if adv.headline:
                print(f"  → {adv.headline}", flush=True)
            if not plan:
                time.sleep(args.interval)
                continue

            # 只有准备阶段能买东西；战斗/选秀里下单只会误触
            if st.phase != Phase.PLANNING and any(
                    isinstance(a, (A.BuyShop, A.Reroll, A.BuyXP, A.SellBench)) for a in plan):
                plan = [a for a in plan if not isinstance(
                    a, (A.BuyShop, A.Reroll, A.BuyXP, A.SellBench))]

            # 同一份计划连续重复说明没生效（或演练没真点），别刷屏也别乱点
            sig = (st.stage, st.phase, st.gold, tuple(st.shop_names), tuple(a.describe() for a in plan))
            if sig == last_sig:
                repeats += 1
                if repeats >= 2:
                    if args.live:
                        print("  计划连续 2 轮没变化，操作可能没生效，跳过本轮", flush=True)
                    time.sleep(args.interval)
                    continue
            else:
                repeats = 0
            last_sig = sig

            plan = plan[:args.max_actions]
            if ex is None:
                for a in plan:
                    print(f"  ▷ [演练] {a.describe()}", flush=True)
            else:
                try:
                    for a in plan:
                        ex.execute(a)
                        print(f"  ▶ {a.describe()}", flush=True)
                        time.sleep(0.35)
                except AbortError as e:
                    print(f"  中止：{e}", flush=True)
                    break
            elapsed = time.monotonic() - t0
            time.sleep(max(0.0, args.interval - elapsed))
    finally:
        vision.stop()
    print(f"结束，跑了 {games} 局", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
