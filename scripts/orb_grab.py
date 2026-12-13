"""棋盘资源球采集：检测蓝色问号球，逐个点掉并验证消失。

只在对局内（planning/combat）使用；点球是安全操作，不会移动棋子。
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np


# 资源球：亮青色圆环（H≈85~115, S>130, V>130），直径约 50~60px @1774×1136。
ORB_HSV_LO = (85, 130, 130)
ORB_HSV_HI = (115, 255, 255)
# 实测（4-1 五球帧）：青色环 35~41 × 43~46、面积 1046~1297。
# **不要做形态学闭运算**：棋盘格线也是青色，闭 7×7 会把球和格线糊成一片，只剩 2 个能分开。
ORB_MIN_AREA, ORB_MAX_AREA = 700, 2000
ORB_MIN_SIDE, ORB_MAX_SIDE = 30, 58


def _board_mask(shape) -> np.ndarray:
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (int(.50 * w), int(.47 * h)), (int(.30 * w), int(.28 * h)), 0, 0, 360, 255, -1)
    return mask


def find_orbs(image: np.ndarray) -> list[dict]:
    """返回棋盘上的资源球，按面积从大到小。坐标是归一化的 (x, y)。"""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, ORB_HSV_LO, ORB_HSV_HI)
    mask = cv2.bitwise_and(mask, _board_mask(image.shape))
    count, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    found = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if not (ORB_MIN_AREA <= area <= ORB_MAX_AREA):
            continue
        if not (ORB_MIN_SIDE <= bw <= ORB_MAX_SIDE and ORB_MIN_SIDE <= bh <= ORB_MAX_SIDE):
            continue
        if not (0.72 < bw / bh < 1.38):
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        found.append({'x': cx / w, 'y': cy / h, 'px': (int(cx), int(cy)),
                      'size': (int(bw), int(bh)), 'area': int(area)})
    found.sort(key=lambda o: -o['area'])
    return found


def grab_orbs(capture, executor, *, rounds: int = 12, verbose=print) -> int:
    """反复检测并点击，直到没有球或到轮数上限。返回点了几个。"""
    taken = 0
    for attempt in range(rounds):
        image, _ = capture.grab()
        orbs = find_orbs(image)
        if not orbs:
            verbose(f'  第{attempt + 1}轮：没有资源球了')
            break
        orb = orbs[0]
        verbose(f'  第{attempt + 1}轮：点 ({orb["px"][0]},{orb["px"][1]}) 尺寸{orb["size"]} 面积{orb["area"]}')
        executor.tap((orb['x'], orb['y']))
        taken += 1
        time.sleep(0.55)
    return taken


def main() -> int:
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from dataclasses import replace

    from jccbrain.actuator.executor import create_executor
    from jccbrain.actuator.layout import Layout
    from jccbrain.actuator.safety import SafetyGuard
    from jccbrain.core.settings import Settings
    from jccbrain.vision.eye.adb_capture import AdbCapture

    settings = Settings.load()
    cap = AdbCapture()
    executor = create_executor(replace(settings.actuator, dry_run=False), Layout.load(), SafetyGuard())
    try:
        print('开始采集资源球…')
        n = grab_orbs(cap, executor)
        print(f'共点了 {n} 个')
    finally:
        cap.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
