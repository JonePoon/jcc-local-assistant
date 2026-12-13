"""安卓模拟器视觉后端：画面来源换成 ADB，识别流程完全复用 PyEye。

为什么只换取帧：
`PyEyeProvider` 的识别链路（OCR 区域、棋子特征、血条、商店、羁绊）都是按
「一帧 BGR 图 + 归一化区域坐标」工作的，跟画面从哪来无关。
所以把 `_make_capture()` 换成 `AdbCapture` 就够了。

**前提**：模拟器分辨率必须和原项目拟合时的尺寸一致（1774×1136），
否则 `regions.json` 里的区域框会整体偏移。见 `Layout.android()`。
"""
from __future__ import annotations

import logging
from pathlib import Path

from jccbrain.vision.pyeye import PyEyeProvider

log = logging.getLogger(__name__)


class AdbVisionProvider(PyEyeProvider):
    name = "adb"

    def __init__(self, adb: str = "", serial: str = "", min_interval_s: float = 0.5, db=None,
                 gallery_dir: Path | None = None, ocr: str = "rapid"):
        super().__init__(window_owner="", min_interval_s=min_interval_s, db=db,
                         gallery_dir=gallery_dir, ocr=ocr)
        self.adb = adb
        self.serial = serial

    def _make_capture(self):
        from jccbrain.vision.eye.adb_capture import AdbCapture

        cap = AdbCapture(self.adb, self.serial)
        serial = cap.client.ensure_device()
        w, h = cap.size
        log.info("安卓取帧就绪：%s，%d×%d", serial, w, h)
        return cap

    def status(self) -> dict:
        out = super().status()
        out["backend"] = self.name
        out["serial"] = getattr(getattr(self._capture, "client", None), "serial", "")
        return out
