"""Batch comparison & checkpoint dashboard (`rollout-diff batch`).

Compares many video pairs in one run — either:
  1. One reference run vs a folder of evaluation runs (`good.mp4 eval_dir/`)
  2. Two folders of videos paired by filename or order (`ckpt10k/ ckpt20k/`)
  3. Two LeRobot datasets (local or HF Hub, `ds_a ds_b --episodes 0-9`)
  4. One reference run vs a LeRobot dataset (`good.mp4 ds_b --episodes 0-9`)

Outputs an interactive `index.html` checkpoint dashboard (worst-first sorting, filters,
A/B preview thumbnails, active-time delta stats, a plain-words conclusion, and links into each
episode's full report), plus `summary.md` (PR-ready Markdown table) and `summary.json`.
`match_starts` re-pairs each B run with the A run that started most alike (`--pair start`).
"""
import base64
import html
import json
import re
import weakref
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .core import (START_SCENE_GLOBAL_THR, START_SCENE_MEAN_THR, check_floor, compare, fingerprints,
                   load_run, start_scene_score)
from .hub import _hf_download, is_hub_repo
from .report import COLORS, INFO_KINDS, diff_badge, summary, write_html

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _nat_key(text):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(text))]


def _slugify(text):
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._-")
    return s or "run"


def parse_episodes(spec, total=None, default_limit=20):
    """Parse episode selection like '0-9', '0,2,5,8-10', or '0..4' into sorted unique ints."""
    if spec is None or str(spec).strip() == "":
        if total is None:
            return []
        return list(range(min(int(total), default_limit)))
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*(?:-|\.\.)\s*(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            step = 1 if b >= a else -1
            out.extend(range(a, b + step, step))
        elif part.isdigit():
            out.append(int(part))
        else:
            raise ValueError(f"Invalid --episodes token '{part}' (expected e.g. '0-9' or '0,2,5')")
    seen, uniq = set(), []
    for e in out:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


def _is_single_run(spec):
    s = str(spec)
    if "#" in s:
        return True
    p = Path(s)
    return p.is_file() and p.suffix.lower() in VIDEO_EXTS


def _is_lerobot_dataset(spec):
    s = str(spec)
    if "#" in s:
        return False
    p = Path(s)
    if p.is_dir() and (p / "meta" / "info.json").exists():
        return True
    return is_hub_repo(s)


def _lerobot_total_episodes(spec):
    if is_hub_repo(spec):
        info_p = _hf_download(spec, "meta/info.json")
    else:
        info_p = Path(spec) / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    return int(info.get("total_episodes", 0))


def _list_videos(folder):
    p = Path(folder)
    if not p.is_dir():
        return []
    direct = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
    found = direct if direct else [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
    return sorted(found, key=lambda f: _nat_key(f.relative_to(p).as_posix()))


def resolve_batch_pairs(src_a, src_b, episodes=None, max_pairs=None):
    """Resolve `(src_a, src_b)` into a list of `dict(id, label, a, b)` comparison pairs."""
    a_single = _is_single_run(src_a)
    b_single = _is_single_run(src_b)
    a_ds = _is_lerobot_dataset(src_a)
    b_ds = _is_lerobot_dataset(src_b)

    raw_pairs = []
    if a_single and not b_single:
        if b_ds:
            total = _lerobot_total_episodes(src_b) if not episodes else None
            eps = parse_episodes(episodes, total=total)
            raw_pairs = [(f"ep{e:03d}", str(src_a), f"{src_b}#{e}") for e in eps]
        else:
            vids_b = _list_videos(src_b)
            # Avoid comparing a single reference video against itself if it lives inside src_b
            ref_res = Path(src_a).resolve() if Path(src_a).is_file() else None
            if ref_res is not None:
                vids_b = [v for v in vids_b if v.resolve() != ref_res]
            if episodes:
                idxs = parse_episodes(episodes, total=len(vids_b))
                vids_b = [vids_b[i] for i in idxs if 0 <= i < len(vids_b)]
            raw_pairs = [(v.stem, str(src_a), str(v)) for v in vids_b]
    elif a_ds and b_ds:
        if episodes:
            eps = parse_episodes(episodes)
        else:
            tot = min(_lerobot_total_episodes(src_a), _lerobot_total_episodes(src_b))
            eps = parse_episodes(None, total=tot)
        raw_pairs = [(f"ep{e:03d}", f"{src_a}#{e}", f"{src_b}#{e}") for e in eps]
    elif not a_single and not b_single and not a_ds and not b_ds:
        vids_a = _list_videos(src_a)
        vids_b = _list_videos(src_b)
        map_a = {v.stem: v for v in vids_a}
        map_b = {v.stem: v for v in vids_b}
        common = sorted(set(map_a) & set(map_b), key=_nat_key)
        if common:
            raw_pairs = [(stem, str(map_a[stem]), str(map_b[stem])) for stem in common]
        else:
            n = min(len(vids_a), len(vids_b))
            raw_pairs = [(f"{i + 1:02d}_{vids_b[i].stem}", str(vids_a[i]), str(vids_b[i])) for i in range(n)]
        if episodes:
            idxs = parse_episodes(episodes, total=len(raw_pairs))
            raw_pairs = [raw_pairs[i] for i in idxs if 0 <= i < len(raw_pairs)]
    elif a_single and b_single:
        raw_pairs = [(Path(str(src_b).split("#")[0]).stem, str(src_a), str(src_b))]
    else:
        raise ValueError(
            f"Unsupported batch input combination: A='{src_a}', B='{src_b}'. "
            "Use (ref_video, folder), (folderA, folderB), (datasetA, datasetB), or (ref_video, dataset)."
        )

    if max_pairs is not None and max_pairs > 0:
        raw_pairs = raw_pairs[:int(max_pairs)]

    used = set()
    pairs = []
    for label, a_sp, b_sp in raw_pairs:
        base = _slugify(label)
        slug = base
        k = 2
        while slug in used:
            slug = f"{base}_{k}"
            k += 1
        used.add(slug)
        pairs.append(dict(id=slug, label=str(label), a=a_sp, b=b_sp))
    return pairs


def _first_fp(spec, fps=10, cam="side"):
    # ponytail: decodes the whole run to get frame 0; add a first-frame reader if pairing gets slow
    g, p = fingerprints(load_run(spec, fps=fps, cam=cam)[:1])
    return g[0], p[0]


def start_distance(fp_a, fp_b):
    """Frame-0 difference in units of the start-scene warning bars: below 1.0 = same start scene."""
    mean, glob = start_scene_score(fp_a[1], fp_b[1], fp_a[0], fp_b[0])
    return max(mean / START_SCENE_MEAN_THR, glob / START_SCENE_GLOBAL_THR)


def match_starts(pairs, fps=10, cam="side", first_fp=None, log=print):
    """Re-pair every B run with the A run (among the A runs in `pairs`) whose first frame is most alike.
    A B run that no A run starts like (distance >= 1) gets a `skip` reason instead of an unfair comparison."""
    first_fp = first_fp or (lambda s: _first_fp(s, fps, cam))
    cands = list(dict.fromkeys(p["a"] for p in pairs))
    fps_a = {a: first_fp(a) for a in cands}
    out = []
    for p in pairs:
        fp_b = first_fp(p["b"])
        dist = {a: start_distance(fps_a[a], fp_b) for a in cands}
        best = min(cands, key=dist.get)
        q = dict(p, a=best, start_dist=round(dist[best], 2))
        if dist[best] >= 1.0:
            q["skip"] = f"no A run starts like this one (closest: {best}, {dist[best]:.2f}x the same-scene limit)"
        if log:
            log(f"  {p['label']}: " + (q.get("skip") or f"A = {best} (start {dist[best]:.2f}x limit)"))
        out.append(q)
    return out


def _thumb_b64(frame_rgb, box=None, color_hex="#e11d48", width=220):
    h, w = frame_rgb.shape[:2]
    im = cv2.resize(frame_rgb, (width, max(1, round(h * width / max(w, 1)))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    if box is not None and len(box) == 4:
        hh, ww = bgr.shape[:2]
        x0, y0, x1, y1 = box
        hx = color_hex.lstrip("#")
        rgb = tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4)) if len(hx) == 6 else (225, 29, 72)
        cv2.rectangle(bgr, (int(x0 * ww), int(y0 * hh)), (int(x1 * ww), int(y1 * hh)), (rgb[2], rgb[1], rgb[0]), 2)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(buf).decode() if ok else ""


def _make_pair_thumbs(fa, fb, res, shown):
    path = res.get("path") or []
    sa, sb = res.get("trim_a", (0, len(fa)))[0], res.get("trim_b", (0, len(fb)))[0]
    box, color, step = None, "#e11d48", (len(path) - 1 if path else 0)
    for it in shown:
        if not it.get("info") and it.get("box") and it["kind"] not in INFO_KINDS:
            box = it["box"]
            color = COLORS.get(it["kind"], "#e11d48")
            step = int(it.get("peak_step", it.get("step", step)))
            break
    if path:
        step = max(0, min(len(path) - 1, step))
        ia, jb = path[step]
        fa_f = fa[min(len(fa) - 1, ia + sa)]
        fb_f = fb[min(len(fb) - 1, jb + sb)]
    else:
        fa_f, fb_f = fa[-1], fb[-1]
    return _thumb_b64(fa_f), _thumb_b64(fb_f, box=box, color_hex=color)


def summarize_batch(records):
    """Aggregate per-episode batch records into checkpoint-level KPIs."""
    total = len(records)
    n_error = sum(1 for r in records if r["status"] == "ERROR")
    n_skipped = sum(1 for r in records if r["status"] == "SKIPPED")
    ok_recs = [r for r in records if r["status"] not in ("ERROR", "SKIPPED")]
    n_diff = sum(1 for r in ok_recs if r["n_diffs"] > 0)
    n_clean = len(ok_recs) - n_diff
    clean_pct = round(100.0 * n_clean / max(len(ok_recs), 1), 1) if ok_recs else 0.0

    act_a = [r["active_a"] for r in ok_recs if r.get("active_a") is not None]
    act_b = [r["active_b"] for r in ok_recs if r.get("active_b") is not None]
    act_d = [r["active_delta_s"] for r in ok_recs if r.get("active_delta_s") is not None]
    med_a = round(float(np.median(act_a)), 2) if act_a else 0.0
    med_b = round(float(np.median(act_b)), 2) if act_b else 0.0
    med_d = round(float(np.median(act_d)), 2) if act_d else 0.0

    # whole-run active time only: a run with one slower and one faster step is not counted as both
    n_slower = sum(1 for r in ok_recs if r["active_delta_s"] >= 1.0)
    n_faster = sum(1 for r in ok_recs if r["active_delta_s"] <= -1.0)
    n_start_warn = sum(1 for r in ok_recs if r.get("start_scene_warning"))

    kc = Counter()
    for r in ok_recs:
        for k, v in (r.get("kinds") or {}).items():
            if k not in INFO_KINDS:
                kc[k] += int(v)
    return dict(
        total=total,
        n_ok=len(ok_recs),
        n_clean=n_clean,
        n_diff=n_diff,
        n_error=n_error,
        n_skipped=n_skipped,
        clean_pct=clean_pct,               # share of compared pairs with no difference (not a task success rate)
        median_active_a=med_a,
        median_active_b=med_b,
        median_active_delta_s=med_d,
        n_slower=n_slower,
        n_faster=n_faster,
        n_start_warn=n_start_warn,
        kind_counts=dict(kc.most_common()),
    )


def conclusion(records, stats):
    """The batch in a few plain sentences (dashboard, summary.md and summary.json)."""
    ok = [r for r in records if r["status"] not in ("ERROR", "SKIPPED")]
    if not ok:
        return ["No pair could be compared."]
    out = [f"B differs from A in {stats['n_diff']} of {stats['n_ok']} compared episodes "
           f"({stats['n_clean']} show no difference)."]
    d = stats["median_active_delta_s"]
    timing = (f"median active time {stats['median_active_a']:.1f} s → {stats['median_active_b']:.1f} s ({d:+.1f} s); "
              f"{stats['n_slower']} slower, {stats['n_faster']} faster.")
    out.append((f"B is {'slower' if d > 0 else 'faster'}: " if abs(d) >= 1.0 else "Timing is about the same: ") + timing)
    eps = Counter(k for r in ok for k in r["kinds"])
    if eps:
        out.append("Most common: " + ", ".join(f"`{k}` in {v} episode{'s' if v > 1 else ''}"
                                                for k, v in eps.most_common(3)) + ".")
    worst = max(ok, key=lambda r: (r["n_diffs"], r["active_delta_s"]))
    if worst["n_diffs"]:
        out.append(f"Look first at {worst['label']} ({worst['n_diffs']} differences, {worst['active_delta_s']:+.1f} s).")
    if stats["n_start_warn"]:
        out.append(f"{stats['n_start_warn']} pair(s) started from different scenes: part of their differences may "
                   "come from the start, not the policy.")
    if stats["n_skipped"]:
        out.append(f"{stats['n_skipped']} B run(s) skipped: no A run started like them.")
    if stats["n_error"]:
        out.append(f"{stats['n_error']} episode(s) could not be compared (see the table).")
    return out


def format_markdown(records, stats, name_a, name_b, gated=False, note=""):
    """Render a clean GitHub-Flavored Markdown summary table (PR-comment ready)."""
    lines = [
        f"## rollout-diff batch summary (`{name_a}` → `{name_b}`)",
        "",
        "**Conclusion:** " + " ".join(conclusion(records, stats)),
        "",
        (f"- **Episodes:** {stats['total']} total · **{stats['n_clean']} clean** · "
         f"**{stats['n_diff']} with diffs** ({stats['clean_pct']:.1f}% clean)"
         + (f" · **{stats['n_skipped']} skipped**" if stats["n_skipped"] else "")
         + (f" · **{stats['n_error']} errors**" if stats["n_error"] else "")),
        (f"- **Median active time:** {stats['median_active_a']:.1f} s → {stats['median_active_b']:.1f} s "
         f"(**{stats['median_active_delta_s']:+.1f} s**) · {stats['n_slower']} slower, {stats['n_faster']} faster"),
    ]
    if stats["kind_counts"]:
        parts = ", ".join(f"`{k}` ×{v}" for k, v in stats["kind_counts"].items())
        lines.append(f"- **Difference types:** {parts}")
    if stats["n_start_warn"]:
        lines.append(f"- **Start-scene warnings:** {stats['n_start_warn']} pair(s) started from different scenes")
    if note:
        lines.append(f"- **Mode:** {note}")
    lines += [
        "",
        "| Episode | Status | Active Time | Differences | Report |",
        "| :--- | :---: | :---: | :--- | :---: |",
    ]
    rank = {"ERROR": 0, "SKIPPED": 2}
    ordered = sorted(records, key=lambda r: (rank.get(r["status"], 1), -r["n_diffs"], -r.get("end_score", 0.0)))
    for r in ordered:
        if r["status"] in rank:
            lines.append(f"| `{r['label']}` | {r['status']} | – | {r['top_text'].replace('|', '/')} | – |")
            continue
        t_str = f"{r['active_a']:.1f} s → {r['active_b']:.1f} s ({r['active_delta_s']:+.1f} s)"
        diff_txt = r["top_text"].replace("|", "/") if r["top_text"] else "no differences"
        href = f"[open]({r['report_href']})" if r.get("report_href") else "–"
        lines.append(f"| `{r['label']}` | **{r['badge']}** | {t_str} | {diff_txt} | {href} |")
    return "\n".join(lines) + "\n"


def write_dashboard_html(records, stats, out_path, name_a, name_b, gated=False, note=""):
    """Write a self-contained interactive HTML checkpoint dashboard (`index.html`)."""
    if stats["n_error"] and stats["n_ok"] == 0:
        badge_txt, badge_cls = f"{stats['n_error']} ERRORS", "fail"
    elif stats["n_diff"] == 0:
        badge_txt, badge_cls = ("ALL PASS" if gated else "ALL CLEAN"), "pass"
    else:
        badge_txt = f"{stats['n_diff']} / {stats['n_ok']} " + ("FAILED" if gated else "WITH DIFFS")
        badge_cls = "fail" if gated else "diff"

    payload = dict(
        records=[{k: v for k, v in r.items() if k != "items"} for r in records],
        stats=stats,
        colors=COLORS,
        info_kinds=sorted(INFO_KINDS),
    )
    meta_parts = [f"A: {html.escape(str(name_a))}", f"B: {html.escape(str(name_b))}"]
    if note:
        meta_parts.append(html.escape(str(note)))
    bold = lambda s: re.sub(r"`([^`]+)`", r"<b>\1</b>", html.escape(s))
    concl = "".join("<li>" + bold(s) + "</li>" for s in conclusion(records, stats))
    page = (
        DASHBOARD_TEMPLATE
        .replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))   # names cannot close the <script>
        .replace("__BADGE__", html.escape(badge_txt))
        .replace("__BCLASS__", badge_cls)
        .replace("__META__", " &middot; ".join(meta_parts))
        .replace("__CONCLUSION__", concl)
    )
    Path(out_path).write_text(page, encoding="utf-8")


def _memoize_robot_mask(robot_fn):
    """Wrap a robot cut-out callable so repeated reference / `--also` videos are masked once per batch."""
    if robot_fn is None:
        return None
    cache = {}

    def _wrapped(frames, idx, run_motion):
        key = (id(frames), frames.shape, int(idx[0]), int(idx[-1]), len(idx))
        if key not in cache:
            cache[key] = robot_fn(frames, idx, run_motion)
            weakref.finalize(frames, cache.pop, key, None)   # run freed: drop its masks (a new run may reuse its id)
        return cache[key]

    return _wrapped


def _bare_rec(pair, i, status, text):
    """Table row for a pair that was skipped or could not be compared."""
    return dict(id=pair["id"], index=i, label=pair["label"], spec_a=pair["a"], spec_b=pair["b"], report_href=None,
                status=status, badge=status, badge_cls="fail" if status == "ERROR" else "skip", n_diffs=0, kinds={},
                dur_a=0.0, dur_b=0.0, active_a=None, active_b=None, active_delta_s=None, end_score=0.0,
                start_scene_warning=None, start_dist=pair.get("start_dist"), top_text=text,
                thumb_a="", thumb_b="", items=[])


def run_batch(pairs, out_dir, name_a="", name_b="", fps=10, cam="side", fp="global",
              alike=None, idle=None, spatial=True, spatial_thr=None, mid_thr=None,
              world_diff_mode=False, channels=False, arm_diff=False, track=False,
              robot=None, change_model=None, match_model=None, also=None,
              min_s=1.0, gated=False, note="", floor=None, reports="all", log=print):
    """Execute a full batch comparison, writing per-episode HTML reports + `index.html` + `summary.md/json`.
    `floor`: a `rollout-diff calibrate` result; adds its timing check and PASS/FAIL. `reports="diff"`: write
    per-episode reports only for pairs with differences. Pairs with a `skip` reason are listed, not compared."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    frame_cache = {}
    robot_cached = _memoize_robot_mask(robot)
    todo = [p for p in pairs if not p.get("skip")]
    uses = Counter([p["a"] for p in todo] + [p["b"] for p in todo])

    def _get_frames(spec):
        if spec in frame_cache:
            return frame_cache[spec]
        frames = load_run(spec, fps=fps, cam=cam)
        if uses[spec] > 1:          # only runs used again (the reference) stay in RAM; one-off runs are freed
            frame_cache[spec] = frames
        return frames

    goods_frames = [load_run(g, fps=fps, cam=cam) for g in (also or [])]
    records = []
    for i, pair in enumerate(pairs, start=1):
        label, sp_a, sp_b, slug = pair["label"], pair["a"], pair["b"], pair["id"]
        if pair.get("skip"):
            records.append(_bare_rec(pair, i, "SKIPPED", pair["skip"]))
            if log:
                log(f"[{i}/{len(pairs)}] {label}: SKIPPED ({pair['skip']})")
            continue
        if log:
            log(f"[{i}/{len(pairs)}] {label}: {sp_a}  vs  {sp_b}")
        try:
            fa = _get_frames(sp_a)
            fb = _get_frames(sp_b)
            kw = dict(fps=fps, fp=fp, alike=alike, idle=idle)
            if world_diff_mode and spatial:
                from . import world_diff
                res = compare(fa, fb, spatial=False, **kw)
                res["spatial"] = world_diff.spot_world(
                    fa, fb, res, goods=goods_frames, change_model=change_model,
                    mask_model=robot_cached, match_model=match_model,
                )
                res["spatial_items"] = res["spatial"]["items"]
            else:
                ckw = dict(kw, spatial=spatial, robot=robot_cached, channels=channels,
                           arm_diff=arm_diff, track=track, spec_a=sp_a, spec_b=sp_b, goods=goods_frames)
                if spatial_thr is not None:
                    ckw["spatial_thr"] = spatial_thr
                if mid_thr is not None:
                    ckw["mid_thr"] = mid_thr
                res = compare(fa, fb, **ckw)

            floor_items = check_floor(res, floor) if floor else None
            shown, verdict = summary(res, min_s=min_s, floor_items=floor_items)
            badge, bcls = diff_badge(shown, gated=gated, verdict=verdict)
            non_info = [it for it in shown if it["kind"] not in INFO_KINDS]
            rep_name = f"{slug}.html" if (reports == "all" or non_info or verdict == "FAIL") else None
            if rep_name:
                write_html(res, fa, fb, str(out_p / rep_name), sp_a, sp_b, min_s=min_s, floor_items=floor_items,
                           floor_note=note, gated=gated)

            (sa, ea), (sb, eb) = res["trim_a"], res["trim_b"]
            act_a, act_b = round((ea - sa) / fps, 2), round((eb - sb) / fps, 2)
            kinds = dict(Counter(it["kind"] for it in non_info))
            top_lines = [f"{it['kind']}: {it['text']}" for it in non_info[:2]]
            if len(non_info) > 2:
                top_lines.append(f"+{len(non_info) - 2} more")
            th_a, th_b = _make_pair_thumbs(fa, fb, res, shown)
            sp = res.get("spatial") or {}
            rec = dict(
                id=slug,
                index=i,
                label=label,
                spec_a=sp_a,
                spec_b=sp_b,
                report_href=rep_name,
                status=verdict if gated else ("DIFF" if non_info else "NO DIFF"),
                badge=badge,
                badge_cls=bcls,
                n_diffs=len(non_info),
                kinds=kinds,
                dur_a=round(res["len_a"] / fps, 2),
                dur_b=round(res["len_b"] / fps, 2),
                active_a=act_a,
                active_b=act_b,
                active_delta_s=round(act_b - act_a, 2),
                end_score=round(float(sp.get("end_score", 0.0)), 3),
                start_scene_warning=res.get("start_scene_warning"),
                start_dist=pair.get("start_dist"),
                top_text=" · ".join(top_lines),
                thumb_a=th_a,
                thumb_b=th_b,
                items=shown,
            )
            if log:
                log(f"    -> {badge:10s} active {act_a:.1f}s -> {act_b:.1f}s ({act_b - act_a:+.1f}s)"
                    + (f"  | {top_lines[0]}" if top_lines else ""))
        except Exception as exc:
            rec = dict(_bare_rec(pair, i, "ERROR", str(exc)), error=str(exc))
            if log:
                log(f"    -> ERROR: {exc}")
        records.append(rec)

    stats = summarize_batch(records)
    na = name_a or (pairs[0]["a"] if pairs else "")
    nb = name_b or (pairs[0]["b"] if pairs else "")
    md_text = format_markdown(records, stats, na, nb, gated=gated, note=note)
    (out_p / "summary.md").write_text(md_text, encoding="utf-8")
    write_dashboard_html(records, stats, out_p / "index.html", na, nb, gated=gated, note=note)

    json_payload = dict(
        a=na, b=nb, note=note, gated=gated, stats=stats, conclusion=conclusion(records, stats),
        records=[{k: v for k, v in r.items() if k not in ("thumb_a", "thumb_b")} for r in records],
    )
    (out_p / "summary.json").write_text(json.dumps(json_payload, indent=1, default=float), encoding="utf-8")
    return dict(records=records, stats=stats, markdown=md_text, out_dir=str(out_p))


DASHBOARD_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>rollout-diff batch dashboard</title>
<style>
:root { --bg:#f4f6f9; --card:#fff; --ink:#16202a; --muted:#5d6b78; --line:#d5dce3; --accent:#e11d48; --ok:#15803d; --warn:#d97706; }
@media (prefers-color-scheme: dark) { :root { --bg:#11151b; --card:#1a2029; --ink:#e6ebf0; --muted:#94a3b8; --line:#2b3544; --accent:#fb7185; --ok:#22c55e; --warn:#f59e0b; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, "Segoe UI", sans-serif; }
main { max-width:1240px; margin:0 auto; padding:20px 16px 48px; display:grid; gap:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
h1 { font-size:21px; margin:0 0 4px; display:flex; flex-wrap:wrap; align-items:center; gap:10px; }
.muted { color:var(--muted); font-size:12.5px; }
.badge { display:inline-block; padding:2px 10px; border-radius:6px; font-weight:700; font-size:12.5px; color:#fff; white-space:nowrap; }
.badge.pass { background:#15803d; } .badge.fail { background:#dc2626; } .badge.diff { background:#ea580c; } .badge.skip { background:#64748b; }
.concl { margin:0; padding-left:20px; } .concl li { margin:3px 0; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.kpi-lbl { font-size:11.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:700; }
.kpi-val { font-size:24px; font-weight:700; margin:4px 0 4px; font-variant-numeric:tabular-nums; }
.bar { height:7px; border-radius:99px; background:var(--line); overflow:hidden; margin-top:8px; }
.bar > i { display:block; height:100%; background:#15803d; }
.pills { display:flex; flex-wrap:wrap; gap:5px; margin-top:6px; }
.tag { display:inline-block; font-size:11px; font-weight:700; padding:2px 7px; border-radius:4px; color:#fff; letter-spacing:.02em; }
.toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:12px; }
.btn { padding:5px 11px; border-radius:6px; border:1px solid var(--line); background:var(--bg); color:var(--ink); cursor:pointer; font:13px/1.2 system-ui; }
.btn.active { background:var(--ink); color:var(--card); border-color:var(--ink); }
.search { padding:5px 10px; border-radius:6px; border:1px solid var(--line); background:var(--bg); color:var(--ink); font:13px system-ui; min-width:190px; }
.sep { flex:1; }
table { width:100%; border-collapse:collapse; }
th, td { text-align:left; padding:10px 8px; border-bottom:1px solid var(--line); vertical-align:middle; }
th { font-size:11.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); }
tr.row { cursor:pointer; transition:background .12s ease; }
tr.row:hover { background:var(--bg); }
.thumbs { display:flex; gap:4px; min-width:196px; }
.thumbs img { width:96px; height:64px; object-fit:cover; border-radius:5px; border:1px solid var(--line); background:#000; display:block; }
.delta { font-weight:700; font-variant-numeric:tabular-nums; }
.delta.slow { color:#d97706; } .delta.fast { color:#2563eb; } .delta.flat { color:var(--muted); }
.warn-pill { display:inline-block; font-size:11px; font-weight:700; color:#b45309; background:rgba(245,158,11,.16); border:1px solid #f59e0b; padding:1px 6px; border-radius:4px; margin-left:6px; }
.open-link { display:inline-block; padding:5px 10px; border-radius:6px; border:1px solid var(--line); text-decoration:none; color:var(--ink); font-weight:600; font-size:12.5px; white-space:nowrap; }
.open-link:hover { border-color:var(--accent); color:var(--accent); }
.empty { text-align:center; padding:28px; color:var(--muted); }
</style></head>
<body><main>
<section class="card">
  <h1>rollout-diff batch <span class="badge __BCLASS__">__BADGE__</span></h1>
  <div class="muted">__META__</div>
</section>
<section class="card"><div class="kpi-lbl" style="margin-bottom:6px">Conclusion</div><ul class="concl">__CONCLUSION__</ul></section>
<section class="kpis" id="kpis"></section>
<section class="card">
  <div class="toolbar">
    <button class="btn active" data-flt="all">All</button>
    <button class="btn" data-flt="diff">Diffs only</button>
    <button class="btn" data-flt="clean">No diff</button>
    <button class="btn" data-flt="slow">Slower</button>
    <span class="sep"></span>
    <input class="search" id="q" type="search" placeholder="Filter episodes or diff text...">
    <select class="btn" id="sort">
      <option value="worst">Sort: Worst first</option>
      <option value="slowest">Sort: Slowest first</option>
      <option value="order">Sort: Episode order</option>
    </select>
  </div>
  <div style="overflow-x:auto">
    <table>
      <thead><tr><th>Preview (A / B)</th><th>Episode</th><th>Status</th><th>Active Time</th><th>Differences</th><th></th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</section>
</main>
<script>
const D = __DATA__;
const S = D.stats;
const esc = s => String(s || "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

// 1. Render KPI cards
const kpiBox = document.getElementById("kpis");
const kindPills = Object.entries(S.kind_counts || {}).map(([k, v]) =>
  `<span class="tag" style="background:${D.colors[k] || '#64748b'}">${esc(k)} &times;${v}</span>`
).join("") || `<span class="muted">None</span>`;
const dSign = S.median_active_delta_s >= 0 ? "+" : "";
kpiBox.innerHTML = `
  <div class="kpi">
    <div class="kpi-lbl">Clean vs Changed</div>
    <div class="kpi-val">${S.n_clean} / ${S.n_ok} clean</div>
    <div class="muted">${S.clean_pct.toFixed(1)}% clean &middot; ${S.n_diff} with diffs${S.n_skipped ? ` &middot; ${S.n_skipped} skipped` : ""}${S.n_error ? ` &middot; ${S.n_error} errors` : ""}</div>
    <div class="bar"><i style="width:${Math.max(0, Math.min(100, S.clean_pct))}%"></i></div>
  </div>
  <div class="kpi">
    <div class="kpi-lbl">Median Active Time</div>
    <div class="kpi-val">${S.median_active_a.toFixed(1)} s &rarr; ${S.median_active_b.toFixed(1)} s</div>
    <div class="muted">median delta <b>${dSign}${S.median_active_delta_s.toFixed(1)} s</b> &middot; ${S.n_slower} slower, ${S.n_faster} faster</div>
  </div>
  <div class="kpi">
    <div class="kpi-lbl">Difference Breakdown</div>
    <div class="pills">${kindPills}</div>
  </div>
  <div class="kpi">
    <div class="kpi-lbl">Scene Health</div>
    <div class="kpi-val">${S.n_start_warn} warnings</div>
    <div class="muted">${S.n_start_warn ? "Start scenes differed on some pairs" : "All pairs matched start scene"} &middot; ${S.total} total episodes</div>
  </div>`;

// Update filter counts
document.querySelector('[data-flt="all"]').textContent = `All (${D.records.length})`;
document.querySelector('[data-flt="diff"]').textContent = `Diffs only (${S.n_diff + S.n_error})`;
document.querySelector('[data-flt="clean"]').textContent = `No diff (${S.n_clean})`;
document.querySelector('[data-flt="slow"]').textContent = `Slower (${S.n_slower})`;

let flt = "all", sortBy = "worst", query = "";
const tbody = document.getElementById("tbody");

function render() {
  let rows = D.records.slice();
  if (flt === "diff") rows = rows.filter(r => r.n_diffs > 0 || r.status === "ERROR");
  else if (flt === "clean") rows = rows.filter(r => r.n_diffs === 0 && r.status !== "ERROR");
  else if (flt === "slow") rows = rows.filter(r => r.active_delta_s >= 1.0);
  if (query) {
    const q = query.toLowerCase();
    rows = rows.filter(r => (r.label + " " + r.top_text + " " + Object.keys(r.kinds || {}).join(" ")).toLowerCase().includes(q));
  }
  if (sortBy === "worst") {
    rows.sort((a, b) => (b.status === "ERROR") - (a.status === "ERROR") || b.n_diffs - a.n_diffs || b.end_score - a.end_score || a.index - b.index);
  } else if (sortBy === "slowest") {
    rows.sort((a, b) => (b.active_delta_s ?? -999) - (a.active_delta_s ?? -999));
  } else {
    rows.sort((a, b) => a.index - b.index);
  }
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty">No episodes match the current filter.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map(r => {
    const thumbs = r.thumb_a ? `<div class="thumbs"><img src="data:image/jpeg;base64,${r.thumb_a}" alt="A"><img src="data:image/jpeg;base64,${r.thumb_b}" alt="B"></div>` : `<span class="muted">–</span>`;
    const tags = Object.entries(r.kinds || {}).map(([k, v]) =>
      `<span class="tag" style="background:${D.colors[k] || '#64748b'}">${esc(k)}${v > 1 ? ` &times;${v}` : ""}</span>`
    ).join(" ");
    const dt = r.active_a != null ? `${r.active_a.toFixed(1)} s &rarr; ${r.active_b.toFixed(1)} s<br><span class="delta ${r.active_delta_s >= 1 ? "slow" : r.active_delta_s <= -1 ? "fast" : "flat"}">${r.active_delta_s >= 0 ? "+" : ""}${r.active_delta_s.toFixed(1)} s</span>` : "–";
    const warn = r.start_scene_warning ? `<span class="warn-pill" title="${esc(r.start_scene_warning)}">Start differs</span>` : "";
    const link = r.report_href ? `<a class="open-link" href="${esc(r.report_href)}" onclick="event.stopPropagation()">Open report &rarr;</a>` : "";
    const click = r.report_href ? `onclick="window.location.href='${esc(r.report_href)}'"` : "";
    return `<tr class="row" ${click}>
      <td>${thumbs}</td>
      <td><b>${esc(r.label)}</b>${warn}<div class="muted" style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(r.spec_b)}">${esc(r.spec_b)}</div></td>
      <td><span class="badge ${esc(r.badge_cls)}">${esc(r.badge)}</span></td>
      <td style="white-space:nowrap">${dt}</td>
      <td><div class="pills" style="margin:0 0 4px">${tags}</div><div class="muted">${esc(r.top_text || "No differences spotted above threshold.")}</div></td>
      <td>${link}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll("[data-flt]").forEach(b => b.onclick = () => {
  document.querySelectorAll("[data-flt]").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); flt = b.dataset.flt; render();
});
document.getElementById("sort").onchange = e => { sortBy = e.target.value; render(); };
document.getElementById("q").oninput = e => { query = e.target.value.trim(); render(); };
render();
</script></body></html>
"""
