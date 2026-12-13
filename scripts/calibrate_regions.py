"""交互式重标定 regions.json 的区域框（针对安卓模拟器这一版 UI）。

原项目的 regions.json 是按 iOS PlayCover 版拟合的；PC/安卓这版顶部栏、商店、等级位置都变了。
这个脚本把当前画面存图，用鼠标框选（或直接输入归一化坐标）覆盖到 `var/regions.json`，
`GameReader` 优先读这个文件，不动仓库里的原版。

    .venv\\Scripts\\python.exe scripts/calibrate_regions.py            # 列出所有区域并显示当前值
    .venv\\Scripts\\python.exe scripts/calibrate_regions.py stage       # 只标 stage
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2  # noqa: E402

from jccbrain.core import paths  # noqa: E402
from jccbrain.vision.eye.adb_capture import AdbCapture  # noqa: E402

BASE = Path(__file__).resolve().parent.parent / "src/jccbrain/vision/eye/regions.json"


def overlay_path() -> Path:
    return paths.var_dir() / "regions.json"


def main(argv: list[str]) -> int:
    spec = json.loads(BASE.read_text(encoding="utf-8"))
    regions = spec["regions"]
    over = {}
    if overlay_path().exists():
        over = json.loads(overlay_path().read_text(encoding="utf-8")).get("regions", {})

    cap = AdbCapture()
    try:
        frame, _ = cap.grab()
    finally:
        cap.close()
    h, w = frame.shape[:2]
    shot = paths.var_dir() / "probe" / "regions" / "_full.png"
    shot.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(shot), frame)

    if not argv:
        print(f"整帧 {w}×{h}，截图 {shot}")
        print(f"覆盖文件 {overlay_path()}")
        print(f"{'区域':16s} {'当前 x,y,w,h':38s} 来源")
        for name, r in regions.items():
            src = "覆盖" if name in over else "原版"
            cur = over.get(name, r)
            print(f"{name:16s} {cur['x']:.4f},{cur['y']:.4f},{cur['w']:.4f},{cur['h']:.4f}   {src}")
        print("\n用法：calibrate_regions.py <区域名> <x> <y> <w> <h>   （归一化 0~1）")
        print("      或 calibrate_regions.py <区域名> --pick  用鼠标框选")
        return 0

    name = argv[0]
    if name not in regions:
        print(f"没有这个区域：{name}")
        return 1

    if len(argv) >= 5 and argv[1] != "--pick":
        x, y, ww, hh = (float(v) for v in argv[1:5])
    else:
        roi = cv2.selectROI(f"框选 {name}（回车确认 / c 取消）", frame, showCrosshair=True)
        cv2.destroyAllWindows()
        if roi[2] <= 0 or roi[3] <= 0:
            print("已取消")
            return 1
        x, y, ww, hh = roi[0] / w, roi[1] / h, roi[2] / w, roi[3] / h

    merged = dict(over)
    base = dict(regions[name])
    base.update({"x": round(x, 4), "y": round(y, 4), "w": round(ww, 4), "h": round(hh, 4)})
    merged[name] = base
    payload = {"app": spec.get("app"), "capture": spec.get("capture"),
               "regions": {**regions, **merged}}
    overlay_path().write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 立刻裁出来核对
    x0, y0 = int(x * w), int(y * h)
    x1, y1 = int((x + ww) * w), int((y + hh) * h)
    patch = frame[y0:y1, x0:x1]
    out = shot.parent / f"_check_{name}.png"
    if patch.size:
        cv2.imwrite(str(out), cv2.resize(patch, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    print(f"已写入 {overlay_path()}：{name} = ({x:.4f}, {y:.4f}, {ww:.4f}, {hh:.4f})")
    print(f"核对图：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
