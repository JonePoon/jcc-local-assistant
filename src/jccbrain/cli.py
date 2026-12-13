"""命令行入口：`jcc <命令>`。不带参数时打开图形界面。"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from jccbrain import __version__
from jccbrain.modes.base import ModeSink


def setup_logging(verbose: bool = False) -> None:
    from logging.handlers import RotatingFileHandler

    from jccbrain.core import paths

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = RotatingFileHandler(paths.log_dir() / "jcc.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if sys.stderr is not None:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(message)s"))
        sh.setLevel(logging.DEBUG if verbose else logging.WARNING)
        root.addHandler(sh)


def _ctx(args):
    from jccbrain.context import AppContext
    from jccbrain.core.settings import Settings

    s = Settings.load()
    if getattr(args, "replay", None):
        s.vision.backend = "replay"
        s.vision.replay_file = args.replay
    if getattr(args, "live", False):
        s.actuator.dry_run = False
    return AppContext(s)


# ---------------------------------------------------------------- 数据
def cmd_db_sync(args) -> int:
    ctx = _ctx(args)
    d = ctx.settings.data
    if args.version:
        d.game_version = args.version
    if args.all:
        ctx.sync_all_seasons(details=not args.quick, progress=print, only_needed=not args.force)
    else:
        ctx.sync(details=not args.quick, progress=print, season_id=args.season)
    return 0


def cmd_db_season(args) -> int:
    ctx = _ctx(args)
    catalog = ctx.db.catalog()
    if args.season_id is not None:
        hit = next((s for s in catalog if args.season_id in (s.id, s.name)), None)
        if not hit:
            print(f"没有这个赛季：{args.season_id}。可选：{'、'.join(f'{s.id}（{s.name}）' for s in catalog)}")
            return 1
        ctx.switch_season(hit.id)
        st = ctx.db.stats()
        hint = f"版本 {st['game_version']}" if not ctx.db.is_empty else "还没同步，先运行 jcc db sync"
        print(f"已切换到 {hit.label}（{hint}）")
        return 0
    synced = ctx.db.synced_seasons()
    for s in catalog + [ctx.db.season] * (ctx.db.season_id not in {x.id for x in catalog}):
        info = synced.get(s.id)
        mark = "*" if s.id == ctx.settings.data.season_id else " "
        state = (f"版本 {info['game_version']}（{info['data_source']}），同步于 {info['synced_at']}" if info else "未同步")
        dataj = "" if s.dataj_set else "  [dataj 无数据]"
        print(f"{mark} {s.id:<16} {s.label:<12} {state}{dataj}")
    return 0


def cmd_db_stats(args) -> int:
    ctx = _ctx(args)
    stats = ctx.db.stats()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if stats["ingame_guides"] > 0:
        print(f"微社区：阵容 {stats['ingame_guides']} 套，带热度 {stats['guides_with_stats']} 套，"
              f"统计日期 {stats['guide_stat_date'] or '—'}")
    print("每个费用的英雄数：", ctx.db.pool_count_by_cost())
    return 0


def cmd_db_intel(args) -> int:
    db = _ctx(args).db
    try:
        if args.augment:
            rows = [r for r in db.augment_stats if r['name'] == args.augment and r['comp_id'] == args.comp
                    and (args.stage is None or r['stage'] == args.stage)]
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0 if rows else 1
        print(json.dumps(db.tempo_profiles, ensure_ascii=False, indent=2))
        return 0
    finally:
        db.close()


def cmd_capture_test(args) -> int:
    if sys.platform != 'win32':
        print('这个取帧检查使用 Windows Graphics Capture。')
        return 2
    if not 1 <= args.frames <= 120:
        print('测试帧数须在 1 到 120 之间。')
        return 2
    from jccbrain.actuator.window import WindowLocator
    from jccbrain.core.settings import Settings
    from jccbrain.vision.eye.capture import CaptureError
    from jccbrain.vision.eye.win_capture import WinWindowCapture, has_visible_content

    capture = WinWindowCapture(WindowLocator(Settings.load().actuator.window_owner))
    elapsed = []
    usable = 0
    window = None
    try:
        for _ in range(args.frames):
            start = time.perf_counter()
            frame, window = capture.grab()
            elapsed.append(round((time.perf_counter() - start) * 1000, 1))
            usable += has_visible_content(frame)
    except CaptureError as exc:
        print(str(exc))
        return 1
    finally:
        capture.close()
    print(json.dumps({'backend': 'WGC', 'process': window.owner, 'client': [window.width, window.height],
                      'frames': len(elapsed), 'non_uniform_frames': usable, 'wait_ms': elapsed}, ensure_ascii=False))
    return 0 if usable == args.frames else 1


def cmd_db_check(args) -> int:
    """检查 DataJ 的公开版本索引。"""
    from jccbrain.core.seasons import DATAJ_SEASONS
    from jccbrain.data.dataj import DatajClient, DatajError

    ctx = _ctx(args)
    try:
        synced = ctx.db.synced_seasons()
        rows = []
        for s in DATAJ_SEASONS:
            info = synced.get(s.id) or {}
            local = info.get('stats_version')
            dataj = DatajClient(ctx.settings.data.base_url, s.dataj_set, ctx.settings.data.request_interval_s)
            try:
                newest = dataj.latest_version()
                if not newest:
                    raise DatajError("版本索引缺少版本号")
                state = '已是最新' if info.get('data_source') == 'dataj' and newest == local else '需要同步'
            except DatajError as e:
                newest, state = None, f"无法确认：{e}"
            finally:
                dataj.close()
            rows.append({"season_id": s.id, "season": s.label, "local": local, "latest": newest, "status": state})
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for row in rows:
                print(f"{row['season_id']} {row['season']}：本地 {row['local'] or '未同步'} / "
                      f"DataJ {row['latest'] or '未知'}，{row['status']}")
        return 1 if any(row["latest"] is None for row in rows) else 0
    finally:
        ctx.close()


def cmd_db_diff(args) -> int:
    from jccbrain.data.archive import ArchiveError, diff_versions

    ctx = _ctx(args)
    try:
        sid = args.season or ctx.db.season_id
        result = diff_versions(ctx.db.path.parent / "raw", sid, args.old_version, args.new_version)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"{sid} {args.old_version} → {args.new_version}：{result['summary']}")
            labels = {"buff": "加强", "nerf": "削弱", "changed": "变化", "added": "新增", "removed": "移除"}
            for c in result["changes"]:
                star = f" {c['star']}星" if "star" in c else ""
                print(f"[{labels[c['direction']]}] {c['name']}{star} {c['field']}：{c['old']} → {c['new']}")
            print(result["note"])
        return 0
    except ArchiveError as e:
        print(f"无法比较本地历史快照：{e}")
        return 1
    finally:
        ctx.close()


def cmd_comps(args) -> int:
    ctx = _ctx(args)
    for c in ctx.enabled_comps(args.source)[: args.top]:
        core = " ".join(("★" if h.is_carry else "") + h.name for h in c.heroes if h.is_core or h.is_carry)
        channel = ' / '.join(label for key, label in (('web', '官网推荐'), ('ingame', '微社区')) if key in c.channels)
        stats = (f"均名 {c.avg_placement!s:<5} 前四 {c.top4_rate}% 登顶 {c.top_rate}%" if c.source == "dataj"
                 else f"{channel}{('·' + c.category) if c.category else ''}")
        print(f"[{c.tier}] {c.name:<10} {stats} 打法 {c.style:<6} 核心：{core}  (id={c.id})")
    return 0


def cmd_hero(args) -> int:
    ctx = _ctx(args)
    h = ctx.db.hero(args.name)
    if not h:
        print("没找到", args.name)
        return 1
    print(f"{h.name}  {h.cost} 费  羁绊：{'、'.join(h.traits)}  射程 {h.attack_range}")
    print(f"技能 {h.skill_name}：{h.skill_desc}")
    for t in h.traits:
        tr = ctx.db.trait(t)
        if tr:
            print(f"  {tr.name}（{tr.kind}）{'/'.join(map(str, tr.breakpoints))}：{' '.join(tr.level_desc)}")
    in_comps = [c.name for c in ctx.db.comps_ranked() if any(x.name == h.name for x in c.heroes)]
    print("出现在阵容：", "、".join(in_comps) or "无")
    return 0


def _parse_taken(items: list[str] | None) -> dict[str, int]:
    out = {}
    for it in items or []:
        name, _, n = it.partition("=")
        out[name] = int(n or 1)
    return out


def cmd_odds(args) -> int:
    from collections import Counter

    from jccbrain.engine.odds import PoolState, hit_odds

    ctx = _ctx(args)
    if not ctx.rules.pool_odds_available:
        print('本赛季需要当局解锁状态及卡池权重，暂无法计算单卡概率')
        return 1
    pool = PoolState.from_db(ctx.db, ctx.rules, Counter(_parse_taken(args.taken)))
    for name in args.names:
        o = hit_odds(pool, name, args.level, args.need)
        if not o:
            print(f"{name}：不在卡池里")
            continue
        print(f"{name}（{o.cost}费）剩 {o.remaining} 张｜单格 {o.slot_prob:.2%}｜单次刷新出现 {o.per_roll:.1%}"
              f"｜期望 {o.expected_per_roll:.2f} 张/次｜凑 {args.need} 张：50% 需 {o.rolls_for_50} 次"
              f"（{o.gold_for_50} 金），80% 需 {o.rolls_for_80} 次（{o.gold_for_80} 金）")
    return 0


def cmd_rolldown(args) -> int:
    from collections import Counter

    from jccbrain.engine.odds import PoolState, simulate_rolldown

    ctx = _ctx(args)
    if not ctx.rules.pool_odds_available:
        print('本赛季需要当局解锁状态及卡池权重，暂无法模拟搜牌')
        return 1
    pool = PoolState.from_db(ctx.db, ctx.rules, Counter(_parse_taken(args.taken)))
    targets = {}
    for t in args.targets:
        name, _, n = t.partition("=")
        targets[name] = int(n or 1)
    r = simulate_rolldown(pool, targets, args.gold, args.level, args.keep, sims=args.sims)
    print(f"{args.level} 级 {args.gold} 金 D 到 {args.keep} 金（模拟 {r.sims} 次）：")
    for n, p in r.hit_rate.items():
        print(f"  {n} 凑齐 {targets[n]} 张：{p:.1%}")
    print(f"  全部凑齐：{r.all_hit_rate:.1%}｜平均刷新 {r.avg_rolls:.1f} 次｜平均剩 {r.avg_gold_left:.1f} 金")
    return 0


# ---------------------------------------------------------------- 模式
class _PrintSink(ModeSink):
    """命令行版输出。

    必须继承 `ModeSink`：模式会调用一堆回调（on_lock_changed / on_watch_changed /
    on_mode_changed …），漏一个就是启动即崩——之前 `jcc autopilot` 就是这么挂的。
    基类全部是空实现，这里只覆盖要打印的那几个。
    """

    def __init__(self, show_advice: bool):
        self.show_advice = show_advice
        self._last = None

    def on_state(self, state): ...

    def on_advice(self, advice):
        if not self.show_advice:
            return
        text = "\n".join(advice.lines())
        if text != self._last:
            self._last = text
            print("\n" + text, flush=True)

    def on_action(self, action, real):
        print(("▶ " if real else "▷ [演练] ") + action.describe(), flush=True)

    def on_log(self, text):
        print(text, flush=True)

    def on_finished(self, mode, reason):
        print(f"[{mode}] 结束：{reason}", flush=True)


def _run_mode(ctx, mode) -> int:
    from jccbrain.modes import ModeRunner

    runner = ModeRunner(ctx)
    problems = runner.start(mode)
    if problems:
        print("无法启动：\n  " + "\n  ".join(problems))
        return 1
    try:
        while runner.running:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n停止中…")
        runner.stop()
    ctx.close()
    return 0


def cmd_advise(args) -> int:
    from jccbrain.modes import AssistantMode

    ctx = _ctx(args)
    if args.once:
        st = ctx.vision.read()
        print("\n".join(ctx.advisor.advise(st, ctx.effective_lock_id()).lines()))
        ctx.close()
        return 0
    return _run_mode(ctx, AssistantMode(ctx, _PrintSink(True)))


def cmd_autoroll(args) -> int:
    from jccbrain.modes import AutoRollMode, RollTarget

    ctx = _ctx(args)
    if args.read_interval_ms is not None:
        ctx.settings.autoroll.read_interval_ms = args.read_interval_ms
    targets = None
    if args.target:
        targets = []
        for t in args.target:
            name, _, star = t.partition("=")
            targets.append(RollTarget(name, int(star or 2)))
    mode = AutoRollMode(ctx, _PrintSink(False), targets, args.keep, args.max_rolls)
    return _run_mode(ctx, mode)


def cmd_label(args) -> int:
    """按位置给单位标名字，写进图库，以后自动认。"""
    from jccbrain.vision.base import create_provider

    ctx = _ctx(args)
    a = ctx.settings.actuator
    vision = create_provider(ctx.settings.vision, ctx.db, a.window_owner,
                             target=a.target, adb_path=a.adb_path, serial=a.serial)
    vision.start()
    try:
        if not args.positions:
            state = vision.read()
            print(f"当前 {state.stage or '?'} {state.phase.value}｜"
                  f"场上 {len(state.board)} 个、备战席 {len(state.bench)} 个")
            print("\n用法：jcc label <位置>=<英雄名> …")
            print("  位置写法：board:行,列（1~4 行 / 1~7 列，1 行=最前排）或 bench:格号（0~8）")
            print("  例：jcc label board:1,4=凯南 bench:0=赛娜")
            for u in state.board:
                if u.x is not None:
                    from jccbrain.actuator.layout import Layout
                    r, c = Layout.load().nearest_hex(u.x, u.y)
                    print(f"  场上 {r}行{c}列 → {u.name or '未识别'}{u.star}星")
            for u in state.bench:
                if u.slot is not None:
                    print(f"  备战席第{u.slot + 1}格 → {u.name or '未识别'}{u.star}星")
            return 0

        from jccbrain.actuator.layout import Layout

        lay = Layout.load()
        bench: dict[int, str] = {}
        board: list[dict] = []
        for item in args.positions:
            where, _, name = item.partition("=")
            if not name:
                print(f"格式不对：{item}（要写成 位置=名字）")
                return 2
            kind, _, coord = where.partition(":")
            if kind == "bench":
                bench[int(coord)] = name
            elif kind == "board":
                r, c = (int(v) for v in coord.split(","))
                x, y = lay.hex_center(r, c)
                board.append({"x": x, "y": y, "name": name})
            else:
                print(f"位置不认识：{where}")
                return 2
        done = vision.label_units(bench=bench, board=board)
        for line in done:
            print(" ", line)
        print(f"\n已写入图库（{len(done)} 条）。之后再遇到同样的棋子会自动认出来。")
        return 0
    finally:
        vision.stop()


def cmd_autopilot(args) -> int:
    from jccbrain.modes import AutopilotMode

    ctx = _ctx(args)
    return _run_mode(ctx, AutopilotMode(ctx, _PrintSink(False)))


def cmd_autoplay(args) -> int:
    from jccbrain.modes import AutoPlayMode

    ctx = _ctx(args)
    mode = AutoPlayMode(ctx, _PrintSink(False), max_games=args.games,
                        stop_after_losses=args.stop_after_losses)
    return _run_mode(ctx, mode)


# ---------------------------------------------------------------- 标定 / 设置
VK_F8, VK_F9, VK_ESCAPE = 0x77, 0x78, 0x1B


def _target_window_owner(settings) -> str:
    """标定时要参照的窗口：安卓走模拟器窗口，本机走游戏窗口。"""
    a = settings.actuator
    if a.target == "adb":
        return "MuMuNxDevice" if "MuMu" not in a.window_owner else a.window_owner
    return a.window_owner


def _wait_hotkey(prompt: str) -> tuple[float, float] | None:
    """等用户把鼠标悬停好再按 F8 记录。返回 None 表示跳过，抛 KeyboardInterrupt 表示中止。

    用 GetAsyncKeyState 轮询而不是 input()：按回车必须切回终端，鼠标一动就跑偏了。
    """
    from jccbrain.actuator.window import mouse_location
    from jccbrain.actuator.win_window import key_pressed

    print(prompt, end="", flush=True)
    prev = {VK_F8: False, VK_F9: False, VK_ESCAPE: False}
    while True:
        for vk in prev:
            now = key_pressed(vk)
            if now and not prev[vk]:
                if vk == VK_F8:
                    print(" 已记录")
                    return mouse_location()
                if vk == VK_F9:
                    print(" 已跳过")
                    return None
                print("\n已中止，未保存")
                raise KeyboardInterrupt
            prev[vk] = now
        time.sleep(0.03)


def _calibrate_points(what: str) -> list[tuple[str, str, str]]:
    """(目标字段, 序号, 提示)。序号 '-' 表示标量字段。"""
    board = [("r1c1", "-", "棋盘**最前排最左**格的中心"),
             ("r1c7", "-", "棋盘**最前排最右**格的中心"),
             ("r4c1", "-", "棋盘**最后排最左**格的中心"),
             ("r4c7", "-", "棋盘**最后排最右**格的中心")]
    buttons = [("refresh_button", "-", "刷新商店按钮"),
               ("xp_button", "-", "购买经验按钮"),
               ("lock_button", "-", "锁定/解锁商店按钮")]
    bench = [("bench0", "-", "备战席**第 1 格**的中心"),
             ("bench8", "-", "备战席**第 9 格**的中心")]
    shop = [("shop_slots", str(i), f"商店**第 {i + 1} 格**卡片中心") for i in range(5)]
    augment = [("augment_options", str(i), f"海克斯**第 {i + 1} 张**卡片中心") for i in range(3)]
    return {"board": board, "buttons": buttons, "bench": bench,
            "shop": shop, "augment": augment,
            "layout": shop + buttons + augment + board + bench}[what]


def cmd_calibrate(args) -> int:
    from jccbrain.actuator.window import WindowLocator, mouse_location

    ctx = _ctx(args)
    if args.what == "shot":
        return _calibrate_shot(ctx)

    owner = _target_window_owner(ctx.settings)
    win = WindowLocator(owner).find(0)
    if not win:
        print(f"找不到目标窗口（进程名包含「{owner}」）。"
              + ("先启动模拟器。" if ctx.settings.actuator.target == "adb"
                 else "先把游戏开到窗口模式并停在一局对局里。"))
        return 1
    lay = ctx.layout
    print(f"游戏窗口 {int(win.width)}×{int(win.height)} @ ({int(win.x)},{int(win.y)})，"
          f"当前基准布局：{lay.profile}")
    print("操作：把鼠标悬停在提示的位置上（不要点击），按 F8 记录；F9 跳过这一项；ESC 中止。")
    print("提示：游戏窗口要可见且没被别的窗口盖住。\n")

    got: dict[str, object] = {}
    list_fields = {"shop_slots": [], "augment_options": []}
    try:
        for field, idx, label in _calibrate_points(args.what):
            if args.what == "board" and idx == "-" and field in ("r1c1", "r1c7"):
                print("（先随便拖一个棋子到棋盘上，好确认格子边界）")
            pt = _wait_hotkey(f"→ {label}：")
            if pt is None:
                continue
            rx, ry = win.to_relative(*pt)
            rx, ry = round(rx, 4), round(ry, 4)
            print(f"   {field}{'' if idx == '-' else '[' + idx + ']'} = ({rx}, {ry})")
            if idx == "-":
                got[field] = (rx, ry)
            else:
                list_fields[field].append((int(idx), (rx, ry)))
    except KeyboardInterrupt:
        return 130

    for field, items in list_fields.items():
        if not items:
            continue
        base = list(getattr(lay, field))
        for i, pt in items:
            while len(base) <= i:
                base.append(pt)
            base[i] = pt
        setattr(lay, field, base)

    if args.what in ("board", "layout") and {"r1c1", "r1c7", "r4c1", "r4c7"} <= got.keys():
        lay.board_corners = {k: got[k] for k in ("r1c1", "r1c7", "r4c1", "r4c7")}
        lay.board_calibrated = True
    for k in ("refresh_button", "xp_button", "lock_button"):
        if k in got:
            setattr(lay, k, got[k])
    if "bench0" in got and "bench8" in got:
        lay.bench_x0, lay.bench_y = got["bench0"]
        lay.bench_step = round((got["bench8"][0] - got["bench0"][0]) / 8, 4)
    if not lay.board_calibrated:
        print("\n注意：棋盘四角还没标全，托管会拒绝操作。补跑 `jcc calibrate board`。")
    lay.save()
    print(f"\n已保存到 {lay_path()}（基准 {lay.profile}）")
    if lay.board_calibrated:
        print("棋盘格心示例：r1c4 =", tuple(round(v, 4) for v in lay.hex_center(1, 4)))
    return 0


def lay_path():
    from jccbrain.core import paths

    return paths.var_dir() / "layout.json"


def _calibrate_shot(ctx) -> int:
    """把当前一帧存成 PNG，用来抠大厅/结算按钮模板。"""
    import cv2

    from jccbrain.core import paths
    from jccbrain.vision.base import create_capture
    from jccbrain.vision.eye.capture import CaptureError

    out_dir = paths.var_dir() / "templates"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = create_capture(ctx.settings)
    try:
        frame, win = cap.grab()
    except CaptureError as e:
        print(f"没取到画面：{e}")
        return 1
    finally:
        cap.close()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"shot-{stamp}.png"
    # 视觉管道全程用 BGR（和 cv2.COLOR_BGR2GRAY 一致），这里原样落盘即可
    cv2.imwrite(str(path), frame)
    # 记下截图时的客户区宽度：窗口以后被缩放时，模板要按这个比例缩放才认得出来
    (out_dir / "_ref.json").write_text(
        json.dumps({"width": int(frame.shape[1]), "height": int(frame.shape[0])}), encoding="utf-8")
    print(f"已保存 {path}（{frame.shape[1]}×{frame.shape[0]}，窗口 {win.owner}）")
    print("把要识别的按钮从这张图里裁出来，存成同目录的 start.png / again.png（可选 confirm.png）。")
    print("裁紧一点、别带太多背景，模板会自动加载，不用再生成索引。")
    return 0


def cmd_config(args) -> int:
    from dataclasses import asdict

    from jccbrain.core.settings import Settings

    s = Settings.load()
    if args.action == "show":
        d = asdict(s)
        if d["llm"]["api_key"]:
            d["llm"]["api_key"] = d["llm"]["api_key"][:4] + "…"
        print(json.dumps(d, ensure_ascii=False, indent=2))
        return 0
    section, _, key = args.key.partition(".")
    target = getattr(s, section) if key else s
    attr = key or section
    if not hasattr(target, attr):
        print("没有这个设置项：", args.key)
        return 1
    old = getattr(target, attr)
    value = args.value
    if isinstance(old, bool):
        value = value.lower() in ("1", "true", "yes", "on")
    elif isinstance(old, int):
        value = int(value)
    elif isinstance(old, float):
        value = float(value)
    setattr(target, attr, value)
    s.save()
    print(f"{args.key} = {value!r}")
    return 0


def cmd_doctor(args) -> int:
    """一键体检：把「能不能真的开始打」这条链从头到尾过一遍。

    每一项都实测，不是读配置：设备连得上吗、分辨率对不对、能不能截到帧、
    视觉读出来的金币/等级/商店合不合理、执行器自检过不过。
    进对局之后先跑这个，全绿了再 `autopilot --live`。
    """
    from dataclasses import replace

    from jccbrain.actuator.executor import create_executor

    ctx = _ctx(args)
    a = ctx.settings.actuator
    lay = ctx.layout
    fails: list[str] = []
    warns: list[str] = []

    def section(title: str) -> None:
        print(f"\n── {title} " + "─" * max(0, 46 - len(title)))

    try:
        section("操作目标")
        print(f"  target      = {a.target}")
        print(f"  坐标布局    = {lay.profile}"
              f"（标定={lay.board_calibrated} 拟合={lay.layout_fit}）")
        if not (lay.board_calibrated or lay.layout_fit):
            fails.append("棋盘坐标既没标定也没有同分辨率拟合，托管会拒绝操作")

        if a.target == "adb":
            section("安卓设备")
            from jccbrain.vision.eye.adb_capture import AdbClient

            try:
                client = AdbClient(a.adb_path, a.serial)
                serial = client.ensure_device()
                print(f"  串号        = {serial}")
                print(f"  adb         = {client.adb}")
                wm = client.screen_size()
                print(f"  wm size     = {wm[0]}×{wm[1]}（横屏时会报竖屏，仅供参考）")
            except Exception as e:  # noqa: BLE001
                fails.append(f"连不上安卓设备：{e}")
                serial = ""

        section("取帧 + 识别")
        try:
            t0 = time.perf_counter()
            ctx.vision.start()
            st = ctx.vision.read()
            ms = st.raw.get("_ms", {})
            print(f"  取帧 {ms.get('capture', '?')} ms ｜ 识别 {ms.get('read', '?')} ms"
                  f" ｜ OCR 格 {ms.get('ocr_cells', '?')} ｜ 总 {int((time.perf_counter()-t0)*1000)} ms")
            print(f"  phase={st.phase.value} stage={st.stage} 金币={st.gold} 等级={st.level}")
            print(f"  商店={st.shop_names}")
            print(f"  棋盘 {len(st.board)} 个单位 ｜ 备战席 {len(st.bench)} 个")
            if st.phase.value in ("unknown", "ended"):
                warns.append(f"当前画面识别为 {st.phase.value}：不在对局里，或画面不是棋盘")
            elif st.gold is None or st.level is None:
                fails.append("读不到金币/等级：识别区域可能和当前分辨率对不上")
            elif not st.shop_open:
                warns.append("商店没打开（战斗阶段或还没进准备期）")
        except Exception as e:  # noqa: BLE001
            fails.append(f"取帧/识别失败：{e}")

        section("执行器自检")
        try:
            ex = create_executor(replace(a, dry_run=False), lay, ctx.guard, ctx.locator)
            problems = ex.preflight()
            print(f"  {type(ex).__name__}")
            for p in problems:
                print(f"  ✗ {p}")
            fails += problems
            if not problems:
                print("  ✓ 无问题")
        except Exception as e:  # noqa: BLE001
            fails.append(f"执行器构造失败：{e}")

        section("结论")
        for w in warns:
            print(f"  ! {w}")
        if fails:
            for f in fails:
                print(f"  ✗ {f}")
            print("\n还不能开打，先解决上面标 ✗ 的。")
            return 1
        if warns:
            # 链路本身是通的，只是画面不在对局里——不能顺着说「可以开打」
            print("  ✓ 链路正常。等进到对局棋盘上再跑一次，确认金币/等级/商店都读得出来，再开 live。")
            return 0
        print("  ✓ 全链路正常，可以 `autopilot --live` 了")
        return 0
    finally:
        ctx.close()


def cmd_vision(args) -> int:
    if args.action == "file":
        return _vision_files(args)
    ctx = _ctx(args)
    try:
        ctx.vision.start()
        if args.action == "status":
            print(json.dumps(ctx.vision.status(), ensure_ascii=False, indent=2)[:3000])
        else:
            st = ctx.vision.read()
            print(json.dumps(st.raw, ensure_ascii=False, indent=2))
    finally:
        ctx.close()
    return 0


def _vision_files(args) -> int:
    """逐张识别本地截图，每张一行 JSON（与 game-eye file 输出格式一致，用于回归对比）。"""
    import tempfile
    from pathlib import Path

    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.pyeye import build_reader

    ctx = _ctx(args)
    reader = build_reader(ctx.db, Path(tempfile.mkdtemp(prefix="jcc-gallery-")), ctx.settings.vision.ocr)
    for f in args.files:
        t0 = time.perf_counter()
        d = reader.read(load_image(f), debug=args.debug)
        d["_ms"] = {"read": int((time.perf_counter() - t0) * 1000), "ocr_cells": reader.last_ocr_cells}
        d["_file"] = Path(f).name
        print(json.dumps(d, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


def cmd_llm(args) -> int:
    """test：测试连接；ask：读一帧（或回放第一帧）后，打印规则建议和大模型建议。"""
    from jccbrain.engine.llm import LLMClient, LLMError, api_key_for

    ctx = _ctx(args)
    cfg = ctx.settings.llm
    if args.action == "preset":
        from jccbrain.engine.llm import PRESETS, apply_preset

        if args.name not in PRESETS:
            for p in PRESETS.values():
                print(f"{p.key:9} {p.title:8} {p.model:15} 平时 {p.effort:4} 海克斯 {p.effort_augment:4} {p.note}")
            return 0
        p = apply_preset(cfg, args.name)
        ctx.settings.save()
        print(f"已切换到「{p.title}」：{p.model}，平时 {p.effort}，海克斯 {p.effort_augment}")
        return 0
    if not (cfg.model and api_key_for(cfg)):
        print('还没配置大模型。请在设置里选模型，OpenAI 官方密钥可从 var/.env 读取。')
        return 1
    client = LLMClient(cfg)
    if args.action == "test":
        try:
            result = client.ping()
        except LLMError as exc:
            print(str(exc))
            return 1
        print(f"{cfg.provider} {cfg.base_url} {cfg.model}（思考 {cfg.reasoning_effort or '默认'}）→ {result}")
        return 0
    st = ctx.vision.read()
    adv = ctx.advisor.advise(st, ctx.effective_lock_id(), ctx.extra_taken)
    print("\n".join(adv.lines()))
    reply = client.advise(st, adv)
    print(f"\nAI（{reply.latency_s:.1f}s）：{reply.headline}")
    for a in reply.actions:
        print("  ·", a)
    if reply.reason:
        print("  理由：", reply.reason)
    if reply.switch_comp and not adv.locked:
        print("  建议转：", reply.switch_comp)
    ctx.close()
    return 0


def cmd_gui(args) -> int:
    from jccbrain.webui.app import run_webui

    return run_webui()


# ---------------------------------------------------------------- 参数
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jcc", description="金铲铲大脑：金铲铲之战 AI 分析决策工具")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("gui", help="打开图形界面（默认）").set_defaults(func=cmd_gui)

    db = sub.add_parser("db", help="游戏数据库").add_subparsers(dest="db_cmd", required=True)
    s = db.add_parser("sync", help="同步最新游戏资料和阵容")
    s.add_argument("--quick", action="store_true", help="只同步基础数据与阵容排行，不拉每个阵容的详情")
    s.add_argument("--version", help="dataj 统计版本，如 18.4（默认最新）")
    s.add_argument("--season", help="指定赛季（官方 id，如 16_S19；默认当前赛季）")
    s.add_argument("--all", action="store_true", help="同步 DataJ 收录的全部赛季")
    s.add_argument("--force", action="store_true", help="和 --all 一起用：不管版本，全部重新同步")
    s.set_defaults(func=cmd_db_sync)
    db.add_parser("stats", help="数据库统计").set_defaults(func=cmd_db_stats)
    s = db.add_parser("intel", help="查看当季已核对的运营攻略，或按名称查询强化统计")
    s.add_argument("--augment", help="强化符文名称")
    s.add_argument("--stage", choices=("2-1", "3-2", "4-2", "all"), help="按回合筛选")
    s.add_argument("--comp", default="", help="DataJ 阵容 ID，留空看全局")
    s.set_defaults(func=cmd_db_intel)
    s = db.add_parser("check", help="检查各赛季官方最新版本（不下载数据文件）")
    s.add_argument("--json", action="store_true", help="输出 JSON")
    s.set_defaults(func=cmd_db_check)
    s = db.add_parser("diff", help="离线比较两个已存档官方版本")
    s.add_argument("old_version")
    s.add_argument("new_version")
    s.add_argument("--season", help="官方赛季 id（默认当前赛季）")
    s.add_argument("--json", action="store_true", help="输出 JSON")
    s.set_defaults(func=cmd_db_diff)
    s = db.add_parser("season", help="列出赛季；带 id 或名称则切换当前赛季：jcc db season 18_S19")
    s.add_argument("season_id", nargs="?")
    s.set_defaults(func=cmd_db_season)

    capture = sub.add_parser('capture', help='检查 Windows 游戏窗口实时取帧').add_subparsers(dest='capture_cmd', required=True)
    s = capture.add_parser('test', help='读取一组连续的游戏客户区帧')
    s.add_argument('--frames', type=int, default=10)
    s.set_defaults(func=cmd_capture_test)

    s = sub.add_parser("comps", help="推荐阵容排行")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--source", default="all", choices=["all", "official", "ingame", "dataj"],
                   help="all 为关联去重排行；official=官网推荐，ingame=微社区原始攻略，dataj=统计；均遵循设置开关")
    s.set_defaults(func=cmd_comps)

    s = sub.add_parser("hero", help="查看英雄")
    s.add_argument("name")
    s.set_defaults(func=cmd_hero)

    s = sub.add_parser("odds", help="刷新概率：jcc odds 绯红树怪 --level 5 --need 3")
    s.add_argument("names", nargs="+")
    s.add_argument("--level", type=int, required=True)
    s.add_argument("--need", type=int, default=1)
    s.add_argument("--taken", nargs="*", help="已被拿走的张数：名字=张数")
    s.set_defaults(func=cmd_odds)

    s = sub.add_parser("rolldown", help="D 牌模拟：jcc rolldown 绯红树怪=6 苍蓝哨戒=6 --gold 60 --level 5")
    s.add_argument("targets", nargs="+", help="名字=还需要的张数")
    s.add_argument("--gold", type=int, required=True)
    s.add_argument("--level", type=int, required=True)
    s.add_argument("--keep", type=int, default=0)
    s.add_argument("--sims", type=int, default=3000)
    s.add_argument("--taken", nargs="*")
    s.set_defaults(func=cmd_rolldown)

    s = sub.add_parser("advise", help="辅助大脑：实时建议（命令行版）")
    s.add_argument("--replay", help="用回放代替实时画面：jsonl 状态文件或截图目录")
    s.add_argument("--once", action="store_true", help="只读一帧")
    s.set_defaults(func=cmd_advise)

    s = sub.add_parser("autoroll", help="自动 D 牌")
    s.add_argument("--target", nargs="*", help="目标：名字=星级，省略则取目标阵容")
    s.add_argument("--keep", type=int, help="保留金币")
    s.add_argument("--max-rolls", type=int)
    s.add_argument("--read-interval-ms", type=int, help="本次 D 牌读画面间隔 ms（不保存设置）")
    s.add_argument("--live", action="store_true", help="真实操作（否则演练）")
    s.add_argument("--replay")
    s.set_defaults(func=cmd_autoroll)

    s = sub.add_parser("label", help="按位置标注棋子身份：jcc label board:1,4=凯南 bench:0=赛娜")
    s.add_argument("positions", nargs="*", help="位置=名字；不带参数则列出当前单位和位置")
    s.set_defaults(func=cmd_label)

    s = sub.add_parser("autopilot", help="全自动托管（只打一局）")
    s.add_argument("--live", action="store_true", help="真实操作（否则演练）")
    s.add_argument("--replay")
    s.set_defaults(func=cmd_autopilot)

    s = sub.add_parser("autoplay", help="自动上分：结算后自动排队开下一局")
    s.add_argument("--games", type=int, default=None, help="最多打几局（默认不限）")
    s.add_argument("--stop-after-losses", type=int, default=3,
                   help="连败几局（第5名及以后算败）自动停；0=不按连败停")
    s.add_argument("--live", action="store_true", help="真实操作（否则演练）")
    s.set_defaults(func=cmd_autoplay)

    s = sub.add_parser("calibrate", help="坐标标定：鼠标悬停到目标上按 F8 记录（F9 跳过 / ESC 中止）")
    s.add_argument("what", choices=["layout", "board", "buttons", "bench", "shop", "augment", "shot"],
                   help="layout=全流程一次点完；shot=存一帧截图用来抠按钮模板")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("config", help="查看/修改设置：jcc config set llm.model deepseek-chat")
    s.add_argument("action", choices=["show", "set"])
    s.add_argument("key", nargs="?")
    s.add_argument("value", nargs="?")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("llm", help="大模型：test 测试连接 / ask 问一次 / preset 切换档位")
    s.add_argument("action", choices=["test", "ask", "preset"])
    s.add_argument("name", nargs="?", help="preset 的档位名，省略则列出全部")
    s.add_argument("--replay", help="ask 时用回放代替实时画面")
    s.set_defaults(func=cmd_llm)

    s = sub.add_parser("doctor", help="一键体检：设备 / 取帧 / 识别 / 执行器，全绿了再开打")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("vision", help="视觉模块：status / read / file 截图…")
    s.add_argument("action", choices=["status", "read", "file"])
    s.add_argument("files", nargs="*", help="file 模式：要识别的截图")
    s.add_argument("--debug", action="store_true", help="附带各区域原始 OCR 文字")
    s.add_argument("--replay")
    s.set_defaults(func=cmd_vision)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    if not getattr(args, "func", None):
        return cmd_gui(args)
    if args.func is cmd_config and args.action == "set" and (not args.key or args.value is None):
        print("用法：jcc config set <分组.项> <值>")
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
