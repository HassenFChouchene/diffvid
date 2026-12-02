"""Score the full `rollout-diff teach` + `check` (end state, timing, mid-run moments) against labels, before and
after the failure/difference split, from one run per task.

    python experiments/check_eval.py                         # every task (data/teach_eval + data/check_eval manifests)
    python experiments/check_eval.py --tasks cups screws --mask-model lastm5a.pt --tag m5

Per task: teach from its good runs, check its labelled runs (--json), then score each run:
  before   = flagged when the check printed anything (any claim, also mid-run moments that left nothing behind)
  failed   = flagged only by failure claims (wrong end state)          <- what a run's verdict now is
  differs  = has difference claims (slower / faster / lasting mid-run moments), shown separately
A failure claim is right when its box overlaps a labelled fault of that run (runs without boxes: run level only).
Writes out/check_eval/<tag>/<task>.json|.html and summary.md / summary.json there.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import teach_eval as TE  # noqa: E402
from rollout_diff import teach as T  # noqa: E402


def tasks(names=None):
    """name -> dict(teach=[paths], runs={path: dict(ok=bool, faults=[...])}, dev=bool)."""
    out = {}
    old = json.loads((ROOT / "data/teach_eval/manifest.json").read_text(encoding="utf-8"))["tasks"]
    for name, t in old.items():
        teach, quiet, fail = TE.task_runs(t)
        runs = {str(p): dict(ok=True) for p in quiet}
        runs.update({str(p): dict(ok=False, faults=f) for p, f in fail.items()})
        out[name] = dict(teach=[str(p) for p in teach], runs=runs, dev=bool(t.get("dev") or t.get("dev_wrong_zone")))
    new = json.loads((ROOT / "data/check_eval/manifest.json").read_text(encoding="utf-8"))["tasks"]
    for name, t in new.items():
        runs = {str(ROOT / p): v for p, v in t.get("runs", {}).items()}
        if "labels" in t:                                   # cups: <set>/<ep> labels, top camera
            lab = json.loads((ROOT / t["labels"]).read_text(encoding="utf-8"))["runs"]
            for k, v in lab.items():
                s, ep = k.split("/")
                if v.get("ok") is not None:
                    runs[str(ROOT / f"data/stacking_cups/{s}/logitech_1/episode_{int(ep):06d}.mp4")] = dict(ok=v["ok"])
            runs.update({str(ROOT / p): dict(ok=True) for p in t.get("unseen_good", [])})
        out[name] = dict(teach=[str(ROOT / p) for p in t["teach"]], runs=runs, dev=False)
    # Blind external LeRobot datasets (included when downloaded under data/blind_kapla & data/blind_glasses)
    kapla = ROOT / "data/blind_kapla"
    if (kapla / "good").is_dir() and (kapla / "anomaly").is_dir():
        kg = sorted((kapla / "good").rglob("episode_*.mp4"))
        ka = sorted((kapla / "anomaly").rglob("episode_*.mp4"))
        if len(kg) >= 7 and ka:
            kruns = {str(p): dict(ok=True) for p in kg[6:]}
            kruns.update({str(p): dict(ok=False) for p in ka})
            out["blind_kapla"] = dict(teach=[str(p) for p in kg[:6]], runs=kruns, dev=False)
    glasses = ROOT / "data/blind_glasses"
    if (glasses / "good").is_dir() and (glasses / "eval_act").is_dir():
        gg = sorted((glasses / "good").rglob("episode_*.mp4"))
        ge = sorted((glasses / "eval_act").rglob("episode_*.mp4"))
        if len(gg) >= 7 and ge:
            good_act = {"episode_000001.mp4", "episode_000004.mp4"}
            gruns = {str(p): dict(ok=True) for p in gg[6:]}
            gruns.update({str(p): dict(ok=(p.name in good_act)) for p in ge})
            out["blind_glasses"] = dict(teach=[str(p) for p in gg[:6]], runs=gruns, dev=False)
    return {k: v for k, v in out.items() if not names or k in names}


def score(task, res):
    """res: the check JSON (list of runs) -> one table row."""
    by = {str(Path(r["run"]).resolve()): r for r in res}
    rows = []
    for path, lab in task["runs"].items():
        r = by.get(str(Path(path).resolve()))
        if r is None:
            continue
        cl = r["claims"]
        fails = [c for c in cl if c.get("type") in ("failure", "error")]
        faults = [f for f in lab.get("faults", []) if f.get("clear", True)]
        rows.append(dict(ok=lab["ok"], before=bool(cl), failed=bool(fails),
                         differs=any(c.get("type") == "difference" for c in cl),
                         found=sum(any(TE.overlaps(c["box"], f["box"]) for c in fails if c.get("box")) for f in faults),
                         n_faults=len(faults),
                         false=(len(fails) if lab["ok"] else
                                sum(not any(TE.overlaps(c["box"], f["box"]) for f in faults) for c in fails if c.get("box"))
                                if faults else 0)))
    good, bad = [r for r in rows if r["ok"]], [r for r in rows if not r["ok"]]
    n = lambda rs, k: f"{sum(r[k] for r in rs)}/{len(rs)}"
    return dict(fail_runs_before=n(bad, "before"), fail_runs_failed=n(bad, "failed"),
                good_runs_before=n(good, "before"), good_runs_failed=n(good, "failed"), good_runs_differ=n(good, "differs"),
                faults_found=f"{sum(r['found'] for r in bad)}/{sum(r['n_faults'] for r in bad)}",
                false_failure_claims=sum(r["false"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--mask-model")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--objects", action="store_true", help="teach and check with the object log (SAM 2.1 / SAM 3)")
    ap.add_argument("--tracker", choices=("sam2", "sam3"), default="sam2", help="object tracker for --objects")
    ap.add_argument("--mirror", help="also copy each task's files here as soon as they exist (e.g. a Google Drive folder)")
    args = ap.parse_args()
    out = ROOT / "out" / "check_eval" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    def mirror(name):                                     # a dropped cloud session keeps everything finished so far
        if args.mirror:
            import shutil
            Path(args.mirror).mkdir(parents=True, exist_ok=True)
            for f in out.glob(f"{name}[._]*"):
                shutil.copy(f, args.mirror)

    def write_summary():
        rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(out.glob("*.row.json"))]
        if not rows:
            return
        (out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        keys = list(rows[0])
        md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + [
            "| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows
        ]
        (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        if args.mirror:
            import shutil
            Path(args.mirror).mkdir(parents=True, exist_ok=True)
            for fn in ("summary.json", "summary.md"):
                shutil.copy(out / fn, args.mirror)
        print("\n".join(md), flush=True)

    # Resume cleanly from mirror folder if a Colab session restarted mid-run
    if args.mirror and Path(args.mirror).is_dir():
        import shutil
        for f in Path(args.mirror).glob("*.row.json"):
            if not (out / f.name).exists():
                shutil.copy(f, out / f.name)
        for f in Path(args.mirror).glob("*.teach"):
            if not (out / f.name).exists():
                shutil.copy(f, out / f.name)
        for f in Path(args.mirror).glob("*.profile.npz"):
            if not (out / f.name).exists():
                shutil.copy(f, out / f.name)

    for name, t in tasks(args.tasks).items():
        if (out / f"{name}.row.json").exists():
            print(f"{name}: already scored", flush=True)
            continue
        t0 = time.time()
        mm = (["--mask-model", args.mask_model] if args.mask_model else []) + (
            ["--objects", "--tracker", args.tracker] if args.objects else []
        )
        model = out / f"{name}.teach"
        teach_s = 0.0
        try:                                              # one broken task must not stop the others in this process
            if not model.exists():
                t_teach0 = time.time()
                T.main_teach(t["teach"] + ["--out", str(model)] + mm)
                teach_s = round(time.time() - t_teach0, 1)
                mirror(name)
            t_chk0 = time.time()
            T.main_check([str(model), *t["runs"], "--out", str(out / f"{name}.html"), "--json", str(out / f"{name}.json")] + mm)
            check_s = round(time.time() - t_chk0, 1)
        except Exception:
            import traceback
            (out / f"{name}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            mirror(name)
            print(f"{name}: FAILED - see {name}.error.txt", flush=True)
            continue
        res = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        total_s = round(time.time() - t0)
        n_vids = (len(t["teach"]) if teach_s > 0 else 0) + len(t["runs"])
        row = dict(task=name + (" (dev)" if t["dev"] else ""), **score(t, res),
                   teach_s=round(teach_s), check_s=round(check_s), seconds=total_s,
                   sec_per_vid=round((teach_s + check_s) / max(n_vids, 1), 2))
        (out / f"{name}.row.json").write_text(json.dumps(row), encoding="utf-8")   # one file per task: parallel-safe
        mirror(name)
        print(row, flush=True)
        write_summary()
    write_summary()


if __name__ == "__main__":
    main()
