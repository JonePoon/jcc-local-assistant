"""开局前自检：确认设备、布局、识别、点击四条链路都活着。

跑：.venv/Scripts/python.exe scripts/preflight_game.py
输出 OK / 需要你处理的问题，一行一条。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from jccbrain.actuator.adb_executor import AdbExecutor          # noqa: E402
from jccbrain.actuator.layout import Layout                     # noqa: E402
from jccbrain.actuator.safety import SafetyGuard                # noqa: E402
from jccbrain.core.settings import ActuatorSettings, Settings   # noqa: E402
from jccbrain.vision.base import create_provider                # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture          # noqa: E402


def main() -> int:
    ok, bad = [], []
    s = Settings.load()
    a = s.actuator

    if a.target != "adb":
        bad.append(f"actuator.target = {a.target}，应为 adb")
    else:
        ok.append("目标 = adb（安卓模拟器）")

    lay = Layout.load(profile=a.profile, target=a.target)
    if lay.profile == "android" and lay.layout_fit:
        ok.append("布局 = android（1774×1136 实测拟合，无需标定）")
    else:
        bad.append(f"布局 = {lay.profile}，layout_fit={lay.layout_fit}")

    cap = AdbCapture(a.adb_path, a.serial)
    try:
        serial = cap.client.ensure_device()
        t0 = time.time()
        frame, _ = cap.grab()
        ms = (time.time() - t0) * 1000
        h, w = frame.shape[:2]
        if (w, h) == (1774, 1136):
            ok.append(f"取帧 {serial} {w}×{h} {ms:.0f}ms")
        else:
            bad.append(f"取帧分辨率 {w}×{h}，应为 1774×1136")
    except Exception as e:                                    # noqa: BLE001
        bad.append(f"取帧失败：{e}")
        return _report(ok, bad)

    ex = AdbExecutor(lay, SafetyGuard(failsafe_corner=False),
                     ActuatorSettings(**{**a.__dict__, "dry_run": False}))
    problems = ex.preflight()
    (bad if problems else ok).extend(problems or ["执行器预检通过"])

    # 识别：用真实 provider 读一帧，看能不能出结构
    vision = create_provider(s.vision, None, a.window_owner,
                             target=a.target, adb_path=a.adb_path, serial=a.serial)
    try:
        vision.start()
        st = vision.read()
        ms = st.raw.get("_ms", {}) if isinstance(getattr(st, "raw", None), dict) else {}
        ok.append(f"识别 phase={st.phase.value} 金币={st.gold} 等级={st.level} "
                  f"商店={len([x for x in st.shop if x])}格")
    except Exception as e:                                    # noqa: BLE001
        bad.append(f"识别失败：{e}")
    finally:
        try:
            vision.stop()
        except Exception:                                     # noqa: BLE001
            pass
        cap.close()
    return _report(ok, bad)


def _report(ok, bad) -> int:
    for line in ok:
        print("  OK  ", line)
    for line in bad:
        print("  需要处理 ", line)
    print()
    print("可以开局。" if not bad else f"{len(bad)} 项需要处理。")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
