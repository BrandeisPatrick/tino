"""Training accuracy and loss over steps 100 to 200 for every repeat of the start that collapsed on the cloud.

    uv run --no-sync python scripts/collapse_probe.py      # reads runs/, trains nothing; see scripts/collapse_probe.sh
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {("2 (collapsed run)", "bf16"): "20261224-193500-tino-adapter-cloud-macstart-s2", ("Mac's own", "fp32"): "20261030-031703-tino-adapter-s2"}
STEPS = range(100, 201, 20)

for d in sorted(glob.glob(f"{ROOT}/runs/*collapse-probe-*")):
    m = re.search(r"probe-(bf16|fp32)(?:-m(\d+))?$", d)
    RUNS[m[2] or "2", m[1]] = os.path.basename(d)
for (masks, dtype), run in sorted(RUNS.items()):
    path = f"{ROOT}/runs/{run}/train_log.jsonl"
    log = {r["step"]: r for r in map(json.loads, open(path)) if "accuracy" in r} if os.path.exists(path) else {}
    if any(s not in log for s in STEPS):
        print(f"masks {masks:18s} {dtype}  stopped before step 200")
        continue
    acc, loss = (sum(log[s][k] for s in STEPS) / len(STEPS) for k in ("accuracy", "loss"))
    print(f"masks {masks:18s} {dtype}  accuracy {acc:.3f}  loss {loss:.3f}  at step 200: {log[200]['accuracy']:.2f}")
