"""Score `rollout-diff teach` / `check` against hand labels of what is wrong at the end of each run.

    python experiments/teach_eval.py                       # all tasks in data/teach_eval/manifest.json
    python experiments/teach_eval.py --tasks dish veg      # some tasks
    python experiments/teach_eval.py --baseline            # also score today's A-vs-B diff (first good run as A)

A claim counts as right when its box overlaps a labelled fault of that run; every claim on a good run is false.
Writes out/teach_eval/<task>.html (the check report) and out/teach_eval/summary.md / summary.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rollout_diff import teach as T  # noqa: E402

BF = "data/botfails/BotFails"
OUT = ROOT / "out" / "teach_eval"
CACHE = OUT / "cache"


def bf_run(stem, split, ep):
    kind = "expert" if split == "normal_train" else "anomaly"
    return sorted((ROOT / BF / split / f"{stem}_{kind}" / "videos" / "chunk-000").glob(f"*/episode_{ep:06d}.mp4"))[0]


def task_runs(t):
    if "bf" in t:
        teach = sorted((ROOT / BF / "normal_train" / f"{t['bf']}_expert" / "videos" / "chunk-000").glob("*/episode_*.mp4"))
        quiet = [bf_run(t["bf"], "test", e) for e in t["quiet_eps"]]
        fail = {bf_run(t["bf"], "test", int(e)): f for e, f in t["fail_eps"].items()}
    else:
        teach, quiet = [ROOT / p for p in t["teach"]], [ROOT / p for p in t["quiet"]]
        fail = {ROOT / p: f for p, f in t["fail"].items()}
    return teach, quiet, fail


def state(path):
    """Cached run state (robot-free start/end pictures and features)."""
    key = hashlib.md5(str(Path(path).resolve()).encode()).hexdigest()[:16]
    f = CACHE / f"{key}.npz"
    if f.exists() and "D_e" in np.load(f).files:              # older caches lack arm reach / depth: recompute
        z = np.load(f)
        return {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
    keep, T.DEPTH = T.DEPTH, True                               # the cache always holds depth; the switch decides use
    try:
        s = T.run_state(str(path))
    finally:
        T.DEPTH = keep
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, S=s["S"].astype(np.float16), E=s["E"].astype(np.float16), valid_s=s["valid_s"],
                        valid_e=s["valid_e"], change=s["change"], start_img=s["start_img"], end_img=s["end_img"],
                        reach=s["reach"], D_s=s["D_s"], D_e=s["D_e"])
    return s


def overlaps(a, b, m=0.05):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    inside = lambda p, q: q[0] - m <= (p[0] + p[2]) / 2 <= q[2] + m and q[1] - m <= (p[1] + p[3]) / 2 <= q[3] + m
    return inter / max(union, 1e-9) >= 0.05 or inside(a, b) or inside(b, a)


def score(claims, faults):
    """-> (right claims, false claims, labelled clear faults found, clear faults)."""
    right = sum(1 for c in claims if any(overlaps(c["box"], f["box"]) for f in faults))
    clear = [f for f in faults if f.get("clear", True)]
    found = sum(1 for f in clear if any(overlaps(c["box"], f["box"]) for c in claims))
    return right, len(claims) - right, found, len(clear)


def baseline_claims(a_path, b_path):
    """Today's A-vs-B diff (OBJECT DIFF channel, public robot cut-out): its boxed items as claims."""
    from rollout_diff.core import compare, load_run
    from rollout_diff.report import INFO_KINDS, summary
    fa, fb = load_run(str(a_path)), load_run(str(b_path))
    res = compare(fa, fb, channels=True, spec_a=str(a_path), spec_b=str(b_path))
    shown, _ = summary(res)
    return [dict(kind=it["kind"], box=it["box"]) for it in shown if it.get("box") and it["kind"] not in INFO_KINDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data" / "teach_eval" / "manifest.json"))
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--small", action="store_true", help="score with --small-parts on")
    ap.add_argument("--variants", action="store_true",
                    help="score each new part on its own: base, +sub-zones, +in-zone, +depth, all on")
    args = ap.parse_args()
    if not args.variants:
        run(args, write=True)
        return
    parts, table = ("SUBZONES", "IN_ZONE", "DEPTH"), []
    for name, on in [("base", ()), ("+sub-zones", ("SUBZONES",)), ("+in-zone", ("IN_ZONE",)),
                     ("+depth", ("DEPTH",)), ("all on", parts)]:
        for k in parts:
            setattr(T, k, k in on)
        for r in run(args):
            table.append(dict(variant=name, **{k: r[k] for k in ("task", "fail_flagged", "faults_found",
                                                                  "false_claims", "good_flagged")}))
    for k in parts:
        setattr(T, k, True)
    keys = list(table[0])
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + \
         ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in table]
    (OUT / "variants.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def run(args, write=False):
    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, detail = [], {}
    log = print if write else (lambda *a, **k: None)
    for name, t in man["tasks"].items():
        if args.tasks and name not in args.tasks:
            continue
        t0 = time.time()
        teach_p, quiet_p, fail = task_runs(t)
        log(f"== {name}: teach {len(teach_p)} good runs, check {len(quiet_p)} good + {len(fail)} failure runs", flush=True)
        model = T.teach([state(p) for p in teach_p], runs=teach_p, task=T.task_text(teach_p[0]), log=None)
        results, recs = [], []
        for p, faults in [(q, []) for q in quiet_p] + list(fail.items()):
            s = state(p)
            claims = T.check(model, s, small_parts=args.small)
            r = dict(run=str(Path(p).relative_to(ROOT)), good=not faults, claims=claims)
            r["right"], r["false"], r["found"], r["clear"] = score(claims, faults)
            if args.baseline:
                bc = baseline_claims(teach_p[0], p)
                r["base_right"], r["base_false"], r["base_found"], _ = score(bc, faults)
                r["base_n"] = len(bc)
            recs.append(r)
            results.append(dict(name=("GOOD " if not faults else "FAIL ") + r["run"], claims=claims, end_img=s["end_img"]))
            log(f"  {'good' if not faults else 'FAIL'} {Path(p).name}: {len(claims)} claim(s), right {r['right']}, "
                  f"false {r['false']}, found {r['found']}/{r['clear']}", flush=True)
        if write:
            T.write_report(model, results, OUT / f"{name}.html")
        good = [r for r in recs if r["good"]]
        bad = [r for r in recs if not r["good"]]
        row = dict(task=name + (" (dev)" if t.get("dev") else "") + (" (dev for WRONG ZONE)" if t.get("dev_wrong_zone") else ""), zones=len(model["meta"]["zones"]),
                   fail_flagged=f"{sum(1 for r in bad if r['claims'])}/{len(bad)}",
                   faults_found=f"{sum(r['found'] for r in bad)}/{sum(r['clear'] for r in bad)}",
                   right_claims=sum(r["right"] for r in recs), false_claims=sum(r["false"] for r in recs),
                   good_flagged=f"{sum(1 for r in good if r['claims'])}/{len(good)}", seconds=round(time.time() - t0))
        if args.baseline:
            row.update(base_found=f"{sum(r['base_found'] for r in bad)}/{sum(r['clear'] for r in bad)}",
                       base_false=sum(r["base_false"] for r in recs),
                       base_good_flagged=f"{sum(1 for r in good if r['base_n'])}/{len(good)}")
        rows.append(row)
        detail[name] = dict(meta=model["meta"], runs=recs)
    if write:
        keys = list(rows[0]) if rows else []
        md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + \
             ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
        (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (OUT / "summary.json").write_text(json.dumps(dict(rows=rows, detail=detail), indent=1, default=str), encoding="utf-8")
        print("\n".join(md))
    return rows


if __name__ == "__main__":
    main()
