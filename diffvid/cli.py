"""diffvid: compare two videos of the same robot job.

    diffvid good.mp4 new.mp4 --world-diff --out report.html          (what changed in the world, plus timing)
    diffvid good.mp4 new.mp4 --world-diff --also good2.mp4 good3.mp4  (several good runs: normal variation)
    diffvid good.mp4 new.mp4 --out report.html                       (timing only)
    diffvid data/bb/b1#7 data/bb/b2#5 --cam top --fp residual --out report.html --json diff.json

    diffvid calibrate REF GOOD1 GOOD2 GOOD3 ... --out floor.json [--cam top --fp residual]
    diffvid REF NEW --floor floor.json --out report.html [--end-check]
    diffvid batch REF_OR_DIR_A DIR_OR_DS_B --out dashboard_dir/ [--episodes 0-9 --world-diff]
    diffvid teach GOOD_RUNS... --out task.teach          (learn the task from good runs)
    diffvid check task.teach RUNS... --out check.html    (check any run against it)

--model / --change-model / --mask-model load trained models from a separate package (not part of this repository).

A run is a video file or a LeRobot v3 dataset folder with '#episode'. Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .core import calibrate, check_floor, compare, load_run
from .report import diff_badge, summary, write_html


def _make_logger(quiet=False):
    t0 = time.perf_counter()
    if quiet:
        return (lambda _msg: None), t0

    def _log(msg):
        dt = time.perf_counter() - t0
        print(f"[{dt:5.1f}s] {msg}", flush=True)

    return _log, t0


def _common(ap):
    ap.add_argument("--cam", default=None,
                    help="camera name for LeRobot datasets (default: auto-pick a fixed camera and list available ones)")
    ap.add_argument("--fp", choices=["global", "residual"], default="global",
                    help="global: whole-image fingerprint; residual: ignore the static scene (robot small in view)")
    ap.add_argument("--fps", type=int, default=10)


def _spot():
    """diffnet/ sits next to this package, not inside it: make it importable (editable install or copied folder)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from diffnet import spot
    except ImportError:
        raise SystemExit("--model, --change-model and --mask-model need the trained-model package (diffnet/), "
                         "which is not part of this repository. Leave them out to use the built-in diff.") from None
    return spot


def main_calibrate(argv):
    ap = argparse.ArgumentParser(prog="diffvid calibrate",
                                 description="Learn what 'normal' looks like from good runs of the same job.")
    ap.add_argument("ref", help="reference run (later used as A)")
    ap.add_argument("good", nargs="+", help="at least 3 more good runs")
    _common(ap)
    ap.add_argument("--out", required=True, help="write the calibration (JSON) here")
    ap.add_argument("--model", help="also learn the alarm level of a trained DiffNet (last.pt) for this job")
    ap.add_argument("--adapt", type=int, nargs="?", const=300, default=0, metavar="STEPS",
                    help="with --model: first tune the model to this job on the good runs (default 300 steps, a few "
                         "minutes; needs 5+ good runs) and save it next to --out as <name>.model.pt")
    args = ap.parse_args(argv)
    if args.model and args.fps != 10:
        ap.error("--model needs --fps 10 (the model was trained at 10 fps)")

    print(f"calibrating on {len(args.good)} good runs against {args.ref}")
    if args.fp == "global":                              # timing + a normal profile (what normally varies, where)
        from . import profile
        from .core import fingerprints
        A = fingerprints(load_run(args.ref, args.fps, args.cam))
        goods = (fingerprints(load_run(g, args.fps, args.cam)) for g in args.good)
        prof, light = profile.build(A, goods, fps=args.fps)
        floor = calibrate(A, light, fps=args.fps, fp=args.fp)
        npz = str(Path(args.out).with_suffix(".npz"))
        profile.save(prof, npz)
        floor["profile"] = Path(npz).name
        print(f"normal profile: {len(args.good)} runs -> {npz}")
    else:
        fa = load_run(args.ref, args.fps, args.cam)
        good = [load_run(g, args.fps, args.cam) for g in args.good]
        floor = calibrate(fa, good, fps=args.fps, fp=args.fp)
    if args.model:
        sp = _spot()
        model, s = sp.load_model(args.model)
        print(f"model alarm level from {len(args.good)} good runs ({args.model}):")
        ref, good = load_run(args.ref, args.fps, args.cam), [load_run(g, args.fps, args.cam) for g in args.good]
        tuned = str(Path(args.out).with_suffix(".model.pt")) if args.adapt else None
        floor["model"] = dict(sp.calibrate(model, s, ref, good, tune=args.adapt, save_to=tuned, source=args.model),
                              ckpt=tuned or str(args.model))
        if tuned:
            print(f"model tuned to this job: {tuned}")
        print(f"model: good runs score up to {max(floor['model']['good']):.2f} "
              f"-> unusual above {floor['model']['thr']:.2f}; end state differs above {floor['model']['end_thr']:.2f}")
    floor.update(ref=args.ref, cam=args.cam, good_runs=args.good)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(floor, fh)
    print(f"looks alike below {floor['alike']:.3f} (p99 path cost)")
    for sc in floor["timing"]:
        print(f"timing, {sc['seconds']} s windows: normal spread median {np.nanmedian(sc['spread']):.2f} s, "
              f"alarm above z {sc['thr']:.1f}")
    print(f"end state (experimental): good runs up to {max(floor['end']['good']):.3f} "
          f"-> differs above {floor['end']['thr']:.3f}")
    print(f"wrote {args.out}")
    return 0


def main_batch(argv):
    from .batch import match_starts, resolve_batch_pairs, run_batch

    ap = argparse.ArgumentParser(
        prog="diffvid batch",
        description="Compare many video pairs at once and write a checkpoint HTML dashboard + Markdown/JSON summary.",
    )
    ap.add_argument("a", help="reference video/episode, folder of videos, or LeRobot dataset (local or HF Hub)")
    ap.add_argument("b", help="folder of videos or LeRobot dataset to compare against A")
    _common(ap)
    ap.add_argument("--episodes", help="episode indices/ranges, e.g. '0-9' or '0,2,5-8'")
    ap.add_argument("--max", dest="max_pairs", type=int, help="maximum number of pairs to compare")
    ap.add_argument("--out", required=True, help="output directory for index.html, per-episode HTMLs, summary.md/json")
    ap.add_argument("--markdown", help="optional extra path to write the PR-ready Markdown summary table")
    ap.add_argument("--json", help="optional extra path to write the batch JSON summary")
    ap.add_argument("--alike", type=float, help="cost below which matched frames look alike")
    ap.add_argument("--idle", type=float, help="still-frame threshold")
    ap.add_argument("--no-spatial", action="store_true", help="disable patch-level spatial visual diff")
    ap.add_argument("--spatial-thr", type=float, help="override spatial end-diff threshold")
    ap.add_argument("--mid-thr", type=float, help="override mid-run spatial diff threshold")
    ap.add_argument("--check", action="store_true", help="enable PASS/FAIL gating (exit code 1 if any episode fails)")
    ap.add_argument("--world-diff", action="store_true", help="robot-free world-change diff (SAM 2.1 + DINOv2-reg)")
    ap.add_argument("--mask-model", help="trained robot cut-out model (separate package)")
    ap.add_argument("--change-model", help="with --world-diff: trained start-vs-end change map (separate package)")
    ap.add_argument("--match-model", help="with --world-diff: trained outcome matcher (separate package)")
    ap.add_argument("--channels", action="store_true", help="enable 32x32 OBJECT DIFF and joint-state ARM DIFF")
    ap.add_argument("--arm-diff", action="store_true", help="enable experimental visual arm-mask ARM DIFF")
    ap.add_argument("--track", action="store_true", help="track differing objects with LocoTrack-S (Apache-2.0)")
    ap.add_argument("--no-channels", action="store_true", help="with --mask-model: disable OBJECT DIFF channel")
    ap.add_argument("--also", nargs="*", default=[], help="more good reference runs to suppress normal variation")
    ap.add_argument("--min", type=float, default=1.0, help="hide timing items shorter than this many seconds")
    ap.add_argument("--pair", choices=["name", "start"], default="name",
                    help="name: pair by file name / episode index; start: compare each B with the A run whose first "
                         "frame is most alike, and skip B runs that no A run starts like (fair A/B on eval sets)")
    ap.add_argument("--floor", help="calibration from 'diffvid calibrate' with A as its reference: adds the "
                                    "learnt step-timing check and PASS/FAIL (sets --cam/--fp/--fps/--alike)")
    ap.add_argument("--reports", choices=["all", "diff"], default="all",
                    help="per-episode HTML reports for all pairs, or only for pairs with differences")
    args = ap.parse_args(argv)

    floor = None
    if args.floor:
        floor = json.load(open(args.floor, encoding="utf-8"))
        args.cam, args.fp, args.fps = floor["cam"], floor["fp"], floor["fps"]
        args.alike = args.alike or floor["alike"]
        if args.spatial_thr is None and "spatial" in floor:
            args.spatial_thr = floor["spatial"]["end_thr"]
    pairs = resolve_batch_pairs(args.a, args.b, episodes=args.episodes, max_pairs=args.max_pairs)
    if not pairs:
        raise SystemExit(f"No video pairs found for A='{args.a}' and B='{args.b}'.")
    if floor and any(p["a"] != floor["ref"] for p in pairs):
        raise SystemExit(f"--floor was calibrated with reference {floor['ref']}: use it as A (one reference vs runs).")
    if args.pair == "start":
        print("pairing by start scene (first frames) ...", flush=True)
        pairs = match_starts(pairs, fps=args.fps, cam=args.cam, log=lambda m: print(m, flush=True))

    robot = _spot().mask_model(args.mask_model) if args.mask_model else None
    cm = _spot().change_model(args.change_model) if (args.world_diff and args.change_model) else None
    mtm = _spot().match_model(args.match_model) if (args.world_diff and args.match_model) else None
    use_channels = bool((args.mask_model or args.channels or args.arm_diff or args.track)
                        and not args.no_channels and not args.no_spatial and not args.world_diff)
    notes = []
    if args.world_diff and not args.no_spatial:
        notes.append("world-diff (SAM 2.1 + DINOv2-reg)")
    elif use_channels:
        notes.append("OBJECT DIFF (32x32 plates) + REST DIFF + TIMING")
    if args.track and use_channels:
        notes.append("LocoTrack-S tracking")
    if args.also:
        notes.append(f"{1 + len(args.also)} good runs")
    if args.pair == "start":
        notes.append("paired by start scene")
    if floor:
        notes.append(f"step timing calibrated on {floor['runs']} good runs")
    note = " · ".join(notes)

    print(f"diffvid batch: {len(pairs)} pairs  A={args.a}  B={args.b}", flush=True)
    out = run_batch(
        pairs, args.out, name_a=args.a, name_b=args.b, fps=args.fps, cam=args.cam, fp=args.fp,
        alike=args.alike, idle=args.idle, spatial=not args.no_spatial, spatial_thr=args.spatial_thr,
        mid_thr=args.mid_thr, world_diff_mode=bool(args.world_diff), channels=use_channels,
        arm_diff=bool(args.arm_diff), track=bool(args.track), robot=robot, change_model=cm,
        match_model=mtm, also=args.also, min_s=args.min, gated=bool(args.check or floor), note=note,
        floor=floor, reports=args.reports, log=lambda m: print(m, flush=True),
    )
    if args.markdown:
        Path(args.markdown).write_text(out["markdown"], encoding="utf-8")
        print(f"wrote {args.markdown}")
    if args.json:
        Path(args.json).write_text((Path(args.out) / "summary.json").read_text(encoding="utf-8"), encoding="utf-8")
        print(f"wrote {args.json}")
    st = out["stats"]
    print(f"Batch complete: {st['n_clean']}/{st['n_ok']} clean ({st['clean_pct']:.1f}%), "
          f"median active {st['median_active_a']:.1f} s -> {st['median_active_b']:.1f} s ({st['median_active_delta_s']:+.1f} s)"
          + (f", {st['n_skipped']} skipped (no matching start)" if st["n_skipped"] else ""))
    print(f"Dashboard: {Path(args.out) / 'index.html'}")
    if args.check or floor:
        failed = any(r["status"] in ("FAIL", "ERROR") for r in out["records"])
        return 1 if failed else 0
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "calibrate":
        return main_calibrate(argv[1:])
    if argv and argv[0] == "batch":
        return main_batch(argv[1:])
    if argv and argv[0] in ("teach", "check", "update"): # learn, check, or incrementally update a task model
        from . import teach
        return {"teach": teach.main_teach, "check": teach.main_check, "update": teach.main_update}[argv[0]](argv[1:])
    if argv and argv[0] == "watch":                    # live fixed-camera workcell QA & cycle monitor
        from . import watch
        return watch.main_watch(argv[1:])
    ap = argparse.ArgumentParser(
        prog="diffvid",
        description="Compare robot runs on video and see what went differently.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "commands:\n"
            "  diffvid teach GOOD... --out task.teach         learn a task from a few good runs\n"
            "  diffvid update task.teach --add-good/--add-bad incrementally improve a taught model\n"
            "  diffvid check task.teach RUNS... --out c.html  check new runs against a taught task\n"
            "  diffvid watch task.teach --source 0            live fixed-camera workcell QA & HMI\n"
            "  diffvid batch A B --out dashboard/             compare two folders or datasets\n"
            "  diffvid calibrate REF GOOD... --out f.json     calibrate two-video timing thresholds\n"
            "  diffvid A B --world-diff --out report.html     compare just two runs directly\n"
            "\n"
            "Run 'diffvid <command> --help' for command-specific options."
        ),
    )
    ap.add_argument("a", help="reference run: video file or LeRobot folder#episode")
    ap.add_argument("b", help="run to check")
    _common(ap)
    ap.add_argument("--floor", help="calibration from 'diffvid calibrate' (sets --cam/--fp/--fps/--alike)")
    ap.add_argument("--end-check", action="store_true",
                    help="experimental: also check B's final view on the task patches (needs --floor; "
                         "only meaningful when the robot returns to its start pose)")
    ap.add_argument("--alike", type=float, help="cost below which matched frames look alike (default per --fp)")
    ap.add_argument("--idle", type=float, help="still-frame threshold (default per --fp)")
    ap.add_argument("--no-spatial", action="store_true", help="disable patch-level spatial visual diff")
    ap.add_argument("--spatial-thr", type=float, help="override spatial end-diff threshold (default 0.44)")
    ap.add_argument("--mid-thr", type=float, help="override mid-run spatial diff threshold (default 0.52)")
    ap.add_argument("--check", action="store_true",
                    help="enable PASS/FAIL gating and exit code 1 on failure (automatic with --floor or --object)")
    ap.add_argument("--object", help="also check where this object ends, e.g. 'cube' (name it simply; "
                                     "leave out the colour if it varies between runs)")
    ap.add_argument("--target", help="where the object should end, e.g. 'basket': then B passes when the object ends "
                                     "inside it, like in A, even if the target stands elsewhere in the picture")
    ap.add_argument("--object-tol", type=float, default=3.0,
                    help="the object may end this many object sizes away from where it ends in A (default 3)")
    ap.add_argument("--model", help="trained DiffNet (last.pt): its heatmap and differences instead of the hand-made "
                                    "spatial diff (default: the model of a --floor made with --model)")
    ap.add_argument("--also", nargs="*", default=[],
                    help="with --model or --world-diff: more good runs to compare B with (a --floor adds its good runs; "
                         "--world-diff counts an A change only if half of the good runs make it)")
    ap.add_argument("--model-thr", type=float, default=0.5,
                    help="with --model and no --floor made with --model: the model's chance that counts as different")
    ap.add_argument("--align-view", action="store_true",
                    help="with --model: moving/wrist camera mode (homography-align reference frames + mask out-of-FOV edges)")
    ap.add_argument("--world-diff", action="store_true",
                    help="blind 1-vs-1 robot-free world-change diff (SAM 2.1 + DINOv2-reg, Apache-2.0): masks the moving arm "
                         "and matches persistent start->end world changes 1-to-1 instead of flagging arm shifts")
    ap.add_argument("--change-model", help="with --world-diff: a trained start-vs-end change map (separate package)")
    ap.add_argument("--mask-model", help="a trained robot cut-out model (separate package): with --world-diff it "
                                         "builds the robot-free plates; otherwise enables OBJECT DIFF (32x32 plates) "
                                         "+ robot-masked REST DIFF + TIMING (+ joint-state ARM DIFF when available)")
    ap.add_argument("--channels", action="store_true",
                    help="explicitly enable OBJECT DIFF (32x32 robot-free plates) and joint-state ARM DIFF "
                         "(automatic with --mask-model)")
    ap.add_argument("--arm-diff", action="store_true",
                    help="also enable experimental visual arm-mask ARM DIFF on video-only runs (for arm-only tasks like buttons)")
    ap.add_argument("--track", action="store_true",
                    help="track differing objects with LocoTrack-S (Apache-2.0, 33 MB; adds motion arrows & trajectory details)")
    ap.add_argument("--explain", action="store_true",
                    help="generate a grounded VLM summary on key synced A|B frames (local Qwen2.5-VL via Ollama or HF)")
    ap.add_argument("--explain-model", help="VLM model name/ID (default: qwen2.5vl:7b for Ollama, Qwen/Qwen2.5-VL-7B-Instruct for HF)")
    ap.add_argument("--explain-backend", choices=["auto", "openai", "hf"], default="auto",
                    help="VLM backend: auto (uses running Ollama/URL if available, else local HF), openai (Ollama/vLLM/API), or hf")
    ap.add_argument("--explain-url", help="OpenAI-compatible VLM base URL (e.g. http://127.0.0.1:11434/v1 for Ollama or http://127.0.0.1:8000/v1 for vLLM)")
    ap.add_argument("--explain-4bit", action="store_true", help="with HF VLM backend: load weights in 4-bit quantization (for 8-12 GB GPUs)")
    ap.add_argument("--explain-panels", type=int, default=5, help="max images sent to VLM (overview + B burst + zoomed diff crops; default 5)")
    ap.add_argument("--explain-debug", help="folder to save the exact images and prompt sent to the VLM")
    ap.add_argument("--no-channels", action="store_true",
                    help="with --mask-model: disable OBJECT DIFF channel (16x16 REST DIFF + TIMING only)")
    ap.add_argument("--match-model", help="with --world-diff: a trained Stage 3 world-outcome matcher (separate package)")
    ap.add_argument("--min", type=float, default=1.0, help="hide items shorter than this many seconds")
    ap.add_argument("--out", help="write an HTML report here")
    ap.add_argument("--video", help="write a shareable synced side-by-side diff video (.mp4) or animated GIF (.gif)")
    ap.add_argument("--json", help="write the items as JSON here")
    ap.add_argument("-q", "--quiet", action="store_true", help="hide step-by-step workflow progress logs")
    args = ap.parse_args(argv)
    log, t0 = _make_logger(quiet=args.quiet)

    floor = None
    if args.floor:
        log(f"Loading calibration floor: {args.floor}")
        floor = json.load(open(args.floor, encoding="utf-8"))
        args.cam, args.fp, args.fps = floor["cam"], floor["fp"], floor["fps"]
        args.alike = args.alike or floor["alike"]
        if args.spatial_thr is None and "spatial" in floor:
            args.spatial_thr = floor["spatial"]["end_thr"]
        if args.a != floor["ref"]:
            print(f"note: the calibration was made with reference {floor['ref']}, not {args.a}")

    log(f"Stage: loading videos at {args.fps} fps ...")
    try:
        fa = load_run(args.a, args.fps, args.cam)
        log(f"  A loaded: {Path(args.a).name} ({len(fa)} frames, {len(fa) / args.fps:.1f}s, {fa.shape[2]}x{fa.shape[1]})")
        fb = load_run(args.b, args.fps, args.cam)
        log(f"  B loaded: {Path(args.b).name} ({len(fb)} frames, {len(fb) / args.fps:.1f}s, {fb.shape[2]}x{fb.shape[1]})")
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from None
    kw = dict(spatial=not args.no_spatial, log=log)
    if args.spatial_thr is not None:
        kw["spatial_thr"] = args.spatial_thr
    if args.mid_thr is not None:
        kw["mid_thr"] = args.mid_thr
    cal = (floor or {}).get("model")
    args.model = args.model or (cal or {}).get("ckpt")
    model_note = []
    if args.world_diff and not args.no_spatial:
        from . import world_diff
        res = compare(fa, fb, fps=args.fps, fp=args.fp, alike=args.alike, idle=args.idle, spatial=False, log=log)
        goods = [load_run(g, args.fps, args.cam) for g in args.also]
        if goods:
            log(f"  loaded +{len(goods)} extra good reference run(s)")
        cm = _spot().change_model(args.change_model) if args.change_model else None
        mm = _spot().mask_model(args.mask_model) if args.mask_model else None
        mtm = _spot().match_model(args.match_model) if args.match_model else None
        log("Stage: running robot-free world-change diff (SAM 2.1 + DINOv2-reg) ...")
        res["spatial"] = world_diff.spot_world(fa, fb, res, goods=goods, change_model=cm, mask_model=mm, match_model=mtm)
        res["spatial_items"] = res["spatial"]["items"]
        log(f"  world-diff found {len(res['spatial_items'])} item(s)")
        model_note = ["robot-free world-change diff (SAM 2.1 + DINOv2-reg, Apache-2.0; arm shifts ignored)"
                      + (f" against {1 + len(goods)} good runs" if goods else "")]
    elif args.model and not args.no_spatial:                      # the trained model's heatmap and differences
        if args.fps != 10:
            ap.error("--model needs --fps 10 (the model was trained at 10 fps)")
        sp = _spot()
        log(f"Loading trained model: {args.model}")
        model, s = sp.load_model(args.model)
        goods = [fa] + [load_run(g, args.fps, args.cam) for g in (floor["good_runs"] if floor else []) + args.also]
        thr = cal["thr"] if cal else args.model_thr
        res = compare(fa, fb, fps=args.fps, fp=args.fp, alike=args.alike, idle=args.idle, spatial=False, log=log)
        log("Stage: scoring with trained DiffNet ...")
        res["spatial"] = sp.spot(model, s, goods, fb, res, thr, cal["refs"] if cal else sp.REFS, calibrated=bool(cal),
                                 end_thr=(cal or {}).get("end_thr"), align_view=args.align_view)
        res["spatial_items"] = res["spatial"]["items"]
        model_note = [f"heatmap from the model {Path(args.model).name} against {min(len(goods), sp.REFS)} good runs, "
                      f"alarm level {thr:.2f}" + (" (learnt from good runs)" if cal else "")
                      + (" · view-aligned" if args.align_view else "")]
    elif floor and floor.get("profile") and not args.no_spatial:   # only what no normal run shows, ranked
        from . import profile
        from .core import fingerprints
        log(f"Stage: checking against normal profile ({floor['profile']}) ...")
        prof = profile.load(Path(args.floor).with_name(floor["profile"]))
        A, B = fingerprints(fa), fingerprints(fb)
        res = compare(A, B, fps=args.fps, fp=args.fp, alike=args.alike, idle=args.idle, spatial=False, log=log)
        res["spatial"] = profile.check(prof, A, B, res)
        res["spatial_items"] = res["spatial"]["items"]
    else:
        use_channels = bool((args.mask_model or args.channels or args.arm_diff or args.track) and not args.no_channels and not args.no_spatial)
        if args.mask_model:
            log(f"Loading robot mask model: {args.mask_model}")
            kw["robot"] = _spot().mask_model(args.mask_model)
            model_note = [("4-channel diff (OBJECT + visual ARM + robot-masked REST + TIMING)" if args.arm_diff
                           else "OBJECT DIFF (32x32 plates) + robot-masked REST DIFF + TIMING")
                          if use_channels else "robot cells skipped (robot cut-out model)"]
        elif use_channels:
            model_note = ["OBJECT DIFF (32x32 plates) + REST DIFF + TIMING"]
        if use_channels:
            goods = []
            for g in args.also:
                gf = load_run(g, args.fps, args.cam)
                log(f"  +good ref loaded: {Path(g).name} ({len(gf)} frames, {len(gf) / args.fps:.1f}s)")
                goods.append(gf)
            kw.update(channels=True, arm_diff=bool(args.arm_diff), track=bool(args.track),
                      spec_a=args.a, spec_b=args.b, goods=goods)
            if args.track:
                model_note.append("LocoTrack-S point tracking (Apache-2.0)")
            if goods:
                model_note.append(f"multi-ref object memory bank ({1 + len(goods)} good runs)")
        res = compare(fa, fb, fps=args.fps, fp=args.fp, alike=args.alike, idle=args.idle, **kw)
    floor_items = check_floor(res, floor, args.end_check) if floor else None
    obj_items, notes = None, model_note
    if args.object:
        from .objects import draw, object_items
        log(f"Stage: locating '{args.object}' in both runs (Grounding DINO) ...")
        msgs = []
        obj_items, ta, tb, _ = object_items(fa, fb, args.object, fps=args.fps, tol=args.object_tol,
                                            target=args.target, log=msgs.append)
        fa, fb = draw(fa, ta), draw(fb, tb)              # boxes in the report
        notes += msgs
    shown, verdict = summary(res, args.min, floor_items, obj_items)
    if args.explain:
        from .explain import explain_diff
        try:
            exp = explain_diff(
                res, fa, fb, shown,
                backend=args.explain_backend,
                model=args.explain_model,
                url=args.explain_url,
                load_4bit=bool(args.explain_4bit),
                max_panels=max(2, int(args.explain_panels)),
                debug_dir=args.explain_debug,
                log=log,
            )
            res["explanation"] = exp
            notes = list(notes) + [f"VLM explanation ({exp['model']})"]
        except RuntimeError as exc:
            raise SystemExit(f"Error (--explain): {exc}") from None
    gated = bool(args.check or floor is not None or args.object)
    badge, _ = diff_badge(shown, gated=gated, verdict=verdict)

    print(f"diffvid  A {args.a} ({len(fa) / args.fps:.1f} s)  B {args.b} ({len(fb) / args.fps:.1f} s)", flush=True)
    if res.get("start_scene_warning"):
        print(f"  WARNING: {res['start_scene_warning']}", flush=True)
    for it in shown:
        print(f"  {it['kind']:12s} {it['text']}", flush=True)
    if not shown:
        print(f"  no differences spotted above threshold", flush=True)
    if res.get("explanation"):
        exp = res["explanation"]
        print(f"VLM Explanation ({exp.get('model', 'vlm')} · outcome={exp.get('outcome_match', 'uncertain')}):", flush=True)
        print(f"  {exp.get('headline', '')}", flush=True)
        if exp.get("root_cause") and exp["root_cause"].lower() != "none":
            print(f"  Root cause: {exp['root_cause']}", flush=True)
        for od in exp.get("object_diffs") or []:
            bid = f"[#{od['box_id']}] " if od.get("box_id") is not None else ""
            print(f"  - {bid}{od.get('object', 'object')}: {od.get('what_happened', '')}", flush=True)
        for ob in exp.get("observations") or []:
            print(f"  * {ob}", flush=True)
    print(f"Result: {verdict}" if gated else f"Summary: {badge}", flush=True)
    for n in notes:
        print(f"  note: {n}", flush=True)
    note = " · ".join(([f"calibrated on {floor['runs']} good runs"] if floor else []) + notes)
    if args.out:
        log(f"Stage: writing interactive HTML report -> {args.out} ...")
        write_html(res, fa, fb, args.out, args.a, args.b, args.min, floor_items, note, obj_items, gated=gated)
        print(f"wrote {args.out}", flush=True)
    if args.video:
        from .export import write_video
        log(f"Stage: rendering synced side-by-side video -> {args.video} ...")
        write_video(res, fa, fb, args.video, args.a, args.b, min_s=args.min,
                    floor_items=floor_items, obj_items=obj_items, gated=gated)
        print(f"wrote {args.video}", flush=True)
    if args.json:
        log(f"Stage: writing JSON summary -> {args.json} ...")
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(a=args.a, b=args.b, summary=badge, verdict=verdict if gated else None,
                           fps=args.fps, fp=args.fp, alike=res["alike"],
                           trim_a=res["trim_a"], trim_b=res["trim_b"],
                           start_scene_score=res.get("start_scene_score"),
                           start_scene_warning=res.get("start_scene_warning"),
                           explanation=res.get("explanation"),
                           items=shown, all_items=res["items"]), fh, indent=1, default=float)
        print(f"wrote {args.json}", flush=True)
    log(f"Done in {time.perf_counter() - t0:.1f}s.")
    return (0 if verdict == "PASS" else 1) if gated else 0


if __name__ == "__main__":
    sys.exit(main())
