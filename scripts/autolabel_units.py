"""自动标注棋子身份：点单位 → 读右侧面板名字 → 抽外观特征 → 存进图库。

为什么这么做：Windows/安卓没有 Apple Vision 的 FeaturePrint，只能自建特征模型，
而自建模型需要「外观 → 名字」的配对样本。人工一张张标太慢，就借用游戏自己
的详情面板——点一下它就告诉你是谁，顺便把外观抠下来当样本。

用法：
    # 1) 先看现在场上有哪些单位（只读，不点）
    python scripts/autolabel_units.py scan

    # 2) 自动标注（会点棋子，建议在备战/规划阶段跑）
    python scripts/autolabel_units.py run --limit 8

    # 3) 看图库攒了多少
    python scripts/autolabel_units.py stats
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jccbrain.actuator.executor import create_executor  # noqa: E402
from jccbrain.actuator.layout import Layout  # noqa: E402
from jccbrain.actuator.safety import SafetyGuard  # noqa: E402
from jccbrain.core import paths  # noqa: E402
from jccbrain.core.settings import Settings  # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture  # noqa: E402
from jccbrain.vision.eye.image import Region  # noqa: E402
from jccbrain.vision.eye.ocr import create_engine  # noqa: E402
from jccbrain.vision.eye.units import feature_print  # noqa: E402

# 单位详情面板（1774×1136 实测）。点单位后从右侧弹出。
PANEL_NAME = Region(.8286, .1039, .0958, .0414)
PANEL_COST = Region(.8286, .1496, .0507, .0308)
# 面板存在判据：面板左侧那条金色竖边
PANEL_EDGE = Region(.7690, .12, .012, .40)


def crop_norm(img: np.ndarray, region: Region) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0 = int(region.x * w), int(region.y * h)
    x1, y1 = int((region.x + region.w) * w), int((region.y + region.h) * h)
    return img[max(0, y0):y1, max(0, x0):x1]


def panel_open(img: np.ndarray) -> bool:
    """面板开了没有：左侧金边要够亮够黄。"""
    patch = crop_norm(img, PANEL_EDGE)
    if patch.size == 0:
        return False
    b, g, r = (patch[..., i].astype(np.int16) for i in range(3))
    gold = (r > 120) & (g > 90) & (b < 110) & (r - b > 40)
    # 沿列取最大覆盖，竖边应当贯穿整条
    return float(gold.mean(axis=0).max()) > 0.55


def read_name(img: np.ndarray, ocr) -> str:
    patch = crop_norm(img, PANEL_NAME)
    if patch.size == 0:
        return ""
    lines = ocr.recognize_batch([ocr.prepare(patch)], ["zh-Hans", "en-US"], ["panel_name"])[0]
    text = "".join(line.text for line in lines)
    return "".join(text.split())


class Labeler:
    def __init__(self, args):
        self.settings = Settings.load()
        self.layout = Layout.android()
        self.capture = AdbCapture()
        self.ocr = create_engine(self.settings.vision.ocr)
        self.executor = create_executor(
            type(self.settings.actuator)(**{**self.settings.actuator.__dict__, "dry_run": False}),
            self.layout, SafetyGuard())
        self.out_dir = paths.var_dir() / "unit_labels"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.limit = args.limit
        self.wait = args.wait

    def grab(self) -> np.ndarray:
        img, _ = self.capture.grab()
        return img

    def close(self):
        self.capture.close()

    def scan(self) -> list[dict]:
        """只读：看场上单位（不点，靠现有识别拿坐标）。"""
        from jccbrain.context import AppContext
        from jccbrain.vision.base import create_provider
        ctx = AppContext(self.settings)
        provider = create_provider(ctx.settings.vision, ctx.db, "", target="adb")
        provider.start()
        try:
            state = provider.read()
        finally:
            provider.stop()
            ctx.close()
        units = []
        for u in list(state.board) + list(state.bench):
            units.append({"name": u.name, "known": u.known, "star": u.star,
                          "x": u.x, "y": u.y, "slot": u.slot, "zone": u.zone})
        return units

    def label_one(self, point: tuple[float, float], zone: str) -> dict | None:
        """点一下、读名字、抓特征。返回 None 表示这次没成功。"""
        self.executor.tap(point)
        time.sleep(self.wait)
        img = self.grab()
        if not panel_open(img):
            return None
        name = read_name(img, self.ocr)
        if not name:
            return None
        # 关掉面板，免得挡住下一个单位
        self.executor.tap(point)
        time.sleep(.25)
        # 特征从「未选中」那一帧抠，避免选中光效污染外观
        clean = self.grab()
        fp = feature_print(self._unit_crop(clean, point))
        if fp is None:
            return None
        return {"name": name, "zone": zone, "x": point[0], "y": point[1],
                "fp": fp, "crop": self._unit_crop(clean, point)}

    def _unit_crop(self, img: np.ndarray, point: tuple[float, float]) -> np.ndarray:
        """以落点为锚抠一块正方形，边长按窗口高取，和训练/推理保持一致。"""
        h, w = img.shape[:2]
        size = int(.075 * h)
        cx, cy = int(point[0] * w), int(point[1] * h)
        # 单位模型一般画在落点上方，往下挪一点更贴模型本体
        cy = cy - int(.012 * h)
        x0, y0 = cx - size // 2, cy - size // 2
        x1, y1 = x0 + size, y0 + size
        pad = max(0, -x0, -y0, x1 - w, y1 - h)
        if pad:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
        return img[y0:y1, x0:x1]

    def run(self, units: list[dict]) -> int:
        saved = 0
        for u in units:
            if saved >= self.limit:
                break
            if u.get("x") is None or u.get("y") is None:
                continue
            got = self.label_one((u["x"], u["y"]), u.get("zone", "board"))
            if not got:
                print(f"  跳过 ({u['x']:.3f},{u['y']:.3f})：面板没开或读不出名字")
                continue
            self._save(got)
            saved += 1
            print(f"  标注 {got['name']} @ {got['zone']} ({got['x']:.3f},{got['y']:.3f})")
        return saved

    def _save(self, got: dict) -> None:
        stamp = time.strftime("%H%M%S")
        base = self.out_dir / f"{got['name']}_{stamp}_{int(got['x']*1000)}"
        cv2.imwrite(str(base.with_suffix(".png")), got["crop"])
        np.save(str(base.with_suffix(".npy")), got["fp"])
        meta = base.with_suffix(".json")
        meta.write_text(json.dumps({"name": got["name"], "zone": got["zone"],
                                    "x": got["x"], "y": got["y"]},
                                   ensure_ascii=False), encoding="utf-8")

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for f in self.out_dir.glob("*.json"):
            try:
                name = json.loads(f.read_text(encoding="utf-8"))["name"]
            except (OSError, ValueError, KeyError):
                continue
            counts[name] = counts.get(name, 0) + 1
        return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="棋子自动标注")
    ap.add_argument("action", choices=["scan", "run", "stats"])
    ap.add_argument("--limit", type=int, default=8, help="最多标注几个单位")
    ap.add_argument("--wait", type=float, default=0.9, help="点完等面板出现的秒数")
    args = ap.parse_args()

    lab = Labeler(args)
    try:
        if args.action == "stats":
            counts = lab.stats()
            if not counts:
                print("图库还是空的")
                return 0
            for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                print(f"  {name:10s} {n}")
            print(f"共 {sum(counts.values())} 张，{len(counts)} 个不同单位")
            return 0

        if args.action == "scan":
            for u in lab.scan():
                mark = "✓" if u["known"] else "?"
                print(f"  {mark}{u['name']:8s} {u['zone']:6s} x={u['x']} y={u['y']} slot={u['slot']}")
            return 0

        units = lab.scan()
        todo = [u for u in units if u["x"] is not None and u["y"] is not None]
        print(f"场上 {len(todo)} 个有坐标的单位，开始标注（上限 {args.limit}）")
        n = lab.run(todo)
        print(f"本次标注 {n} 个")
    finally:
        lab.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
