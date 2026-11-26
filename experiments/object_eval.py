"""Object check on the spinning-table runs: reference ok_20 against every other good run and the 3 failures.

    python experiments/object_eval.py [--object cube]
    python experiments/object_eval.py REF RUN [RUN ...] --object "red cube" --cam overhead     (any runs)

Good runs must not get an OBJECT item (false alarms); failures (names containing 'fail') should. Detector boxes are cached in
data/cache/objects/, so the picking rules in rollout_diff/objects.py can be changed and re-checked quickly.
"""
import argparse
import glob
import pickle
from pathlib import Path

from rollout_diff import objects
from rollout_diff.core import load_run

CACHE = Path(__file__).resolve().parent.parent / "data/cache/objects"
NAMES = {}                                  # id(frames) -> run name, for the cache
_detect = objects.detect


def cached_detect(frames, idx, query, min_score=objects.DETECT_MIN):
    f = CACHE / f"{query.replace(' ', '_')}_{NAMES[id(frames)]}.pkl"
    store = pickle.load(open(f, "rb")) if f.exists() else {}
    need = [k for k in idx if k not in store]
    if need:
        store.update(zip(need, _detect(frames, need, query, min_score)))
        CACHE.mkdir(parents=True, exist_ok=True)
        pickle.dump(store, open(f, "wb"))
    return [store[k] for k in idx]


objects.detect = cached_detect


def run(spec):
    f = load_run(spec, 10, args.cam)
    NAMES[id(f)] = Path(spec.replace("#", "_ep")).name
    return f


ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*", help="reference, then the runs to check (default: the spinning-table mp4 files)")
ap.add_argument("--object", default="cube")
ap.add_argument("--cam", default="side")
ap.add_argument("--target")
args = ap.parse_args()
if args.runs:
    ref, runs = args.runs[0], args.runs[1:]
else:
    runs = sorted(p.replace("\\", "/") for p in glob.glob("data/spin/mp4/*.mp4"))
    ref = "data/spin/mp4/ok_20.mp4"
fa = run(ref)
ta = objects.Track(fa, args.object)
flagged = {"ok": 0, "fail": 0}
for b in runs:
    if b == ref:
        continue
    fb = run(b)
    items, *_ = objects.object_items(fa, fb, args.object, ta=ta, target=args.target)
    kind = "fail" if "fail" in Path(b).name else "ok"
    items = [it for it in items if it["kind"] == "OBJECT"]
    flagged[kind] += bool(items)
    print(f"{Path(b).name}: {'OBJECT  ' + items[0]['text'] if items else 'pass'}", flush=True)
n_fail = sum("fail" in Path(r).name for r in runs if r != ref)
print(f"good runs flagged: {flagged['ok']} of {len([r for r in runs if r != ref]) - n_fail}; "
      f"failures flagged: {flagged['fail']} of {n_fail}")
