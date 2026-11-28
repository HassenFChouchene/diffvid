# Contributing to rollout-diff

Contributions are welcome — bug reports, new fixed-camera evaluation pairs, speedups, and PRs.

## Ground rules

1. **Apache-2.0 / permissive models only.** Please do not add non-commercial (`CC BY-NC`) or gated/custom-license weights or code.
2. **No VLM/LLM in the core pipeline.** `rollout-diff` reports *where* and *when* two same-scene runs differ, deterministically and offline.
3. **Measure both hits and false alarms.** Any change to thresholds or detection logic should show real differences gained **without** increasing false alarms on quiet good-vs-good pairs.

## Running the fast test suite

```bash
pip install -e . pytest pillow
python -m pytest tests/ -q
```

All unit tests run on CPU in a few seconds with no model downloads.

## Pull requests

- Keep PRs focused and include a unit test for new behavior.
- By submitting a contribution, you agree that it is licensed under the [Apache License 2.0](LICENSE).
