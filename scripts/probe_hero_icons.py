"""验证：网站英雄立绘能否认出游戏内商店 5 格的棋子。

结论已验证：卡片上的立绘和网站 128×128 是同一张图，全图搜索 1550 得 0.786 @ 90px。
这里在每格小区域内用 70~110px 多尺度搜全部 126 张立绘，看能否逐格认对。
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from jccbrain.core import paths  # noqa: E402

SHOT = Path('var/probe/n.png')
HERO_DIR = paths.var_dir() / 'icons' / 'sMode19_S20' / 'hero'
SHOP_X0, SHOP_W, SLOTS = 0.251, 0.626, 5
CARD_Y0, CARD_Y1 = 0.790, 0.960
SIZES = tuple(range(70, 116, 4))


def load_heroes():
    out = []
    for f in sorted(HERO_DIR.glob('*.png')):
        img = cv2.imread(str(f))
        if img is not None:
            out.append((f.stem, img))
    return out


def best_for_cell(cell: np.ndarray, heroes) -> list[tuple[str, float, int]]:
    scaled = [(hid, [cv2.resize(ic, (s, s)) for s in SIZES])
              for hid, ic in heroes]
    scores = []
    for hid, versions in scaled:
        best = 0.0
        for tpl in versions:
            if tpl.shape[0] > cell.shape[0] or tpl.shape[1] > cell.shape[1]:
                continue
            r = cv2.matchTemplate(cell, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, _ = cv2.minMaxLoc(r)
            if mx > best:
                best = mx
        scores.append((hid, best))
    scores.sort(key=lambda p: -p[1])
    return scores[:3]


def main() -> int:
    img = cv2.imread(str(SHOT))
    if img is None:
        print('读不到截图', SHOT)
        return 1
    h, w = img.shape[:2]
    heroes = load_heroes()
    print('参考库', len(heroes), '张，尺度', SIZES[0], '~', SIZES[-1])

    step = SHOP_W / SLOTS
    t0 = time.perf_counter()
    for slot in range(SLOTS):
        gx0 = SHOP_X0 + slot * step
        x0, x1 = int(gx0 * w), int((gx0 + step) * w)
        cell = img[int(CARD_Y0 * h):int(CARD_Y1 * h), x0:x1]
        if cell.size == 0 or cell.std() < 12:
            print(f'  第{slot + 1}格 空/纯色')
            continue
        top = best_for_cell(cell, heroes)
        print(f'  第{slot + 1}格 -> ' + ', '.join(f'{n}:{s:.3f}' for n, s in top))
    print(f'耗时 {time.perf_counter() - t0:.1f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
