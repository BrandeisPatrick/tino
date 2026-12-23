"""Run the jobs in scripts/cloud.jobs on the cloud machine, one at a time, in legs that survive a restart.

    uv run --no-sync python scripts/cloud_queue.py --minutes 95     # one leg; start it again to go on
    uv run --no-sync python scripts/cloud_queue.py --list

One job per line: a config file, then key=value overrides, `name` among them. A job counts as done when a run with its name
has a final.json, so the committed run records are the queue's memory. An unfinished run (checkpoints/<id>/state.pt)
continues first. A job that fails stops the queue.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# jemalloc (apt-get install libjemalloc2), told to keep freed memory: 332 against 257 training tokens per second with the
# default allocator, and 8.1 against 9.8 GB at the peak. It does not change results.
JEMALLOC = "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"
FAST = {"LD_PRELOAD": JEMALLOC, "MALLOC_CONF": "thp:always,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1,oversize_threshold:0"}


def jobs():
    for line in open(f"{ROOT}/scripts/cloud.jobs"):
        line = line.split("#")[0].split()
        if line:
            yield next(x[5:] for x in line if x.startswith("name=")), line


def runs(name, file):
    return [d for d in sorted(glob.glob(f"{ROOT}/runs/*-{name}")) if re.fullmatch(r"\d{8}-\d{6}-" + re.escape(name), os.path.basename(d))
            and os.path.exists(f"{d}/{file}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=95, help="stop training after this long; the final evaluation may add 20")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for name, line in jobs():
            print("done   " if runs(name, "final.json") else "started" if runs(name, "config.json") else "to do  ", " ".join(line))
        return
    end = time.time() + 60 * args.minutes
    while (left := (end - time.time()) / 60) > 5:
        open_runs = [p.split("/")[-2] for p in sorted(glob.glob(f"{ROOT}/checkpoints/*/state.pt")) if "-smoke/" not in p]
        todo = [line for name, line in jobs() if not runs(name, "final.json")]
        if not open_runs and not todo:
            return print("[queue] every job is done", flush=True)
        what = ["--resume", open_runs[0]] if open_runs else ["--config", todo[0][0], "--set", *todo[0][1:]]
        print(f"[queue] {time.strftime('%F %T')} {' '.join(what)}", flush=True)
        rc = subprocess.run([sys.executable, "-W", "ignore", f"{ROOT}/scripts/train_torch.py", *what, "--max-minutes", str(left)],
                            cwd=ROOT, env=os.environ | (FAST if os.path.exists(JEMALLOC) else {})).returncode
        print(f"[queue] {time.strftime('%F %T')} exit {rc}", flush=True)
        if rc not in (0, 75):
            sys.exit(rc)
    print("[queue] leg over", flush=True)


if __name__ == "__main__":
    main()
