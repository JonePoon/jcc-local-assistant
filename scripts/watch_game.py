"""对局观察器：只识别、不操作。第一局用来验证识别准不准。

每 N 秒读一帧，打印阶段/金币/等级/商店/场上棋子，并把画面存到 var/watch/。
故意不接执行器——第一局先看清楚它认不认得，别上手就乱点。

跑：.venv/Scripts/python.exe scripts/watch_game.py --seconds 600 --interval 2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jccbrain.core import paths                              # noqa: E402
from jccbrain.core.settings import Settings                  # noqa: E402
from jccbrain.vision.base import create_provider             # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=600, help="观察多久")
    ap.add_argument("--interval", type=float, default=2.0, help="读帧间隔秒")
    ap.add_argument("--save-every", type=int, default=15, help="每几帧存一张图（0=不存）")
    args = ap.parse_args()

    s = Settings.load()
    a = s.actuator
    vision = create_provider(s.vision, None, a.window_owner,
                             target=a.target, adb_path=a.adb_path, serial=a.serial)
    out = paths.var_dir() / "watch"
    out.mkdir(parents=True, exist_ok=True)

    vision.start()
    deadline = time.monotonic() + args.seconds
    n = 0
    last_phase = None
    try:
        while time.monotonic() < deadline:
            t0 = time.monotonic()
            try:
                st = vision.read()
            except Exception as e:                            # noqa: BLE001
                print(f"[{n}] 读帧失败：{e}", flush=True)
                time.sleep(args.interval)
                continue
            n += 1
            shop = [x.name for x in st.shop if x]
            board = [(u.name, u.star) for u in st.board if u.known]
            bench = [(u.name, u.star) for u in st.bench if u.known]
            ms = getattr(vision, "last_ms", {}) or {}
            tag = "" if st.phase == last_phase else f"  <-- 阶段变化 {last_phase} → {st.phase.value}"
            last_phase = st.phase
            print(f"[{n}] {st.phase.value:9s} 金={st.gold} 级={st.level} "
                  f"血={st.hp} 回合={st.stage} 商店={shop} "
                  f"场={len(board)} 备={len(bench)} "
                  f"(取帧{ms.get('capture','?')}ms 识别{ms.get('read','?')}ms){tag}", flush=True)
            if board:
                print(f"      场上: {board}", flush=True)
            if bench:
                print(f"      备战: {bench}", flush=True)
            if st.augments:
                print(f"      海克斯候选: {[x.name for x in st.augments]}", flush=True)
            if args.save_every and n % args.save_every == 0:
                import cv2
                img = vision._last_img if hasattr(vision, "_last_img") else None
                if img is not None:
                    cv2.imwrite(str(out / f"{n:05d}-{st.phase.value}.png"), img)
            wait = args.interval - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print("\n手动停止")
    finally:
        vision.stop()
    print(f"\n共 {n} 帧，截图在 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
