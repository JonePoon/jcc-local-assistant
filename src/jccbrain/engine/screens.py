"""屏幕模板匹配：认出「大厅 / 结算」这类局外画面。

局内状态由视觉层（OCR + 棋子特征）负责；但大厅、加载、结算这些界面没有可读的数值，
用模板匹配最省事：从游戏里截一张图，把按钮抠出来存成 PNG，运行时就靠它认路。

模板目录 `var/templates/`：
- `start.png`   大厅的「开始游戏 / 寻找对局」按钮
- `again.png`   结算页的「再来一局」按钮
- `confirm.png` 可选：点了再来一局之后可能弹出的确认按钮

没有模板时 `TemplateSet.ready` 为 False，外层自动循环会直接拒绝启动，
而不是瞎点——瞎点的代价是把点击漏到桌面或点错菜单。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.86
NAMES = ("start", "again", "confirm")
FLAT_STD = 4.0        # 灰度标准差低于这个值就当作没有纹理


FALLBACK_SCALES = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)


def _flat(img: np.ndarray) -> bool:
    if img is None or img.size == 0:
        return True
    flat = img.reshape(-1, 1) if img.ndim == 2 else img.reshape(-1, img.shape[-1])
    return float(flat.std(axis=0).mean()) < FLAT_STD


@dataclass(frozen=True)
class Hit:
    name: str
    score: float
    center: tuple[float, float]        # 客户区相对坐标 0~1


class TemplateSet:
    def __init__(self, directory: Path, threshold: float = DEFAULT_THRESHOLD):
        self.directory = Path(directory)
        self.threshold = threshold
        self._templates: dict[str, np.ndarray] = {}
        self._ref_width = 0.0        # 抠模板时窗口的宽度；0 = 不知道，退回固定缩放梯度
        self._load()

    def _load_ref(self) -> None:
        """`_ref.json` 记着截图时的客户区尺寸，用来在窗口被缩放后正确缩放模板。

        没有它就只能靠猜——按「模板自身宽度」算比例会把 60px 的按钮放大 20 倍。
        """
        path = self.directory / "_ref.json"
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            self._ref_width = float(raw.get("width") or 0)
        except (OSError, ValueError, TypeError):
            log.warning("模板尺寸文件读取失败：%s", path)

    def _load(self) -> None:
        import cv2

        if not self.directory.is_dir():
            return
        self._load_ref()
        for name in NAMES:
            path = self.directory / f"{name}.png"
            if not path.exists():
                continue
            img = cv2.imread(str(path))
            if img is None:
                log.warning("模板读取失败：%s", path)
                continue
            if _flat(img):
                # 纯色/近乎纯色的模板在归一化互相关下会给出 1.0 的假命中，直接拒绝
                log.warning("模板几乎没有纹理，无法可靠匹配，已忽略：%s", path)
                continue
            self._templates[name] = img
        missing = [n for n in NAMES[:2] if n not in self._templates]
        if missing:
            log.info("缺少屏幕模板：%s（目录 %s）", "、".join(missing), self.directory)

    @property
    def ready(self) -> bool:
        """至少要能认出大厅和结算，外层循环才敢跑。"""
        return "start" in self._templates and "again" in self._templates

    @property
    def missing(self) -> list[str]:
        return [n for n in NAMES[:2] if n not in self._templates]

    def reload(self) -> None:
        self._templates.clear()
        self._load()

    def match(self, frame: np.ndarray, name: str) -> Hit | None:
        import cv2

        tpl = self._templates.get(name)
        if tpl is None or frame is None or _flat(tpl):
            return None
        fh, fw = frame.shape[:2]
        th, tw = tpl.shape[:2]
        if th > fh or tw > fw:
            return None
        # 缩放比例 = 当前窗口宽度 / 抠模板时的窗口宽度。
        # 不知道参考宽度时退化成固定梯度；按模板自身宽度算会把按钮放大几十倍。
        ref = getattr(self, "_ref_width", 0.0)
        if ref > 0:
            scales = [fw / ref] if abs(fw / ref - 1.0) > 0.02 else [1.0]
        else:
            scales = FALLBACK_SCALES
        best_score, best_box = -1.0, None
        for scale in scales:
            if abs(scale - 1.0) < 1e-6:
                cand = tpl
            else:
                cand = cv2.resize(tpl, (max(8, int(round(tw * scale))), max(8, int(round(th * scale)))),
                                  interpolation=cv2.INTER_AREA)
            ch, cw = cand.shape[:2]
            if ch > fh or cw > fw:
                continue
            res = cv2.matchTemplate(frame, cand, cv2.TM_CCOEFF_NORMED)
            _min, max_val, _minloc, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = max_val
                best_box = (max_loc[0], max_loc[1], cw, ch)
        if best_box is None or best_score < self.threshold:
            return None
        x, y, w, h = best_box
        return Hit(name, float(best_score), ((x + w / 2) / fw, (y + h / 2) / fh))

    def best(self, frame: np.ndarray) -> Hit | None:
        """按 start → again → confirm 的优先级找第一个命中的。"""
        hits = [h for h in (self.match(frame, n) for n in NAMES) if h]
        return max(hits, key=lambda h: h.score) if hits else None
