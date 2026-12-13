"""用官方英雄头像生成棋子特征库（`UnitReferences` 的初始数据）。

没有这个库，`UnitReferences.match()` 永远返回 None，棋盘上的棋子只能显示成 `?1` `?2`，
站位/装备/追三这些建议全部失效。

数据来源：数据库里每个英雄的 `picture` 字段（`https://img.dataj.cc/images/s19/hero/*.png`）。

注意：头像是 2D 立绘，游戏里是 3D 模型，两者特征分布有差距。
所以生成时对每张头像做多种变换（缩放/亮度/裁边），让匹配阈值更容易命中；
实机跑起来后 `observe()` 会把真正认出来的样本回写进库，逐步收敛。

    .venv\\Scripts\\python.exe scripts/build_unit_refs.py
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402

from jccbrain.context import AppContext                       # noqa: E402
from jccbrain.core import paths                               # noqa: E402
from jccbrain.core.settings import Settings                   # noqa: E402
from jccbrain.vision.eye.unit_embedder import (               # noqa: E402
    FEATURE_SCHEMA, MODEL_NAME, UnitEmbedder, UnitReferences, available_model)

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch(url: str) -> np.ndarray | None:
    try:
        with _opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
            data = r.read()
    except Exception as e:                                    # noqa: BLE001
        print(f"  下载失败 {url}: {e}")
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return img


def variants(icon: np.ndarray) -> list[np.ndarray]:
    """同一张头像的几种变换，覆盖裁边/缩放/亮度的差异。"""
    out = [icon]
    h, w = icon.shape[:2]
    for pad in (0.06, 0.12):
        dy, dx = int(h * pad), int(w * pad)
        out.append(icon[dy:h - dy, dx:w - dx])
    out.append(cv2.convertScaleAbs(icon, alpha=1.15, beta=12))
    out.append(cv2.convertScaleAbs(icon, alpha=0.88, beta=-10))
    return [v for v in out if v.size and v.shape[0] >= 24 and v.shape[1] >= 24]


def main() -> int:
    model = available_model()
    if model is None:
        print("没有特征模型，先跑 scripts/make_embedder_from_torch.py")
        return 1
    emb = UnitEmbedder(model)

    ctx = AppContext(Settings.load())
    db = ctx.db
    refs = UnitReferences(db)
    print(f"赛季 {db.season_id}  补丁 {db.patch if hasattr(db, 'patch') else db.game_version}")
    print(f"特征库路径 {refs.path}")

    heroes = [h for h in db.pool_heroes() if h.picture]
    print(f"待处理英雄 {len(heroes)}")
    ok = skipped = 0
    for i, hero in enumerate(heroes, 1):
        unit_id = refs.ids.get(hero.name)
        if not unit_id:
            skipped += 1
            continue
        icon = fetch(hero.picture)
        if icon is None:
            skipped += 1
            continue
        vecs = []
        for v in variants(icon):
            try:
                vec = emb.extract(v)
            except Exception as e:                            # noqa: BLE001
                print(f"  特征提取失败 {hero.name}: {e}")
                continue
            if vec.size and np.all(np.isfinite(vec)):
                vecs.append(vec.tolist())
        if not vecs:
            skipped += 1
            continue
        refs.entries[unit_id] = vecs
        ok += 1
        if i % 15 == 0:
            print(f"  [{i}/{len(heroes)}] {hero.name} …")

    refs._reindex()
    refs._save()
    print(f"完成：{ok} 个英雄入库，{skipped} 个跳过；索引 {len(refs.labels)} 条")
    print(f"写入 {refs.path}（{refs.path.stat().st_size:,} bytes）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
