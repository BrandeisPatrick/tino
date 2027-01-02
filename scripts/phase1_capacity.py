"""Report compressed wheel sizes from the lock for a dry, offline Linux environment.

Does not install, import ML frameworks, inspect credentials or measure runtime.
Requires uv, Python 3.12 and packaging for compatible wheel tags.
"""
import json
from pathlib import Path
import re
import subprocess
import tomllib

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from tino.phase1_manifest import ROOT


def wheels():
    req = ["uv", "sync", "--dry-run", "--frozen", "--group", "cloud", "--offline", "--no-cache",
           "--no-install-project", "--no-python-downloads"]
    result = subprocess.run(req, cwd=ROOT, capture_output=True, text=True, check=True)
    report = result.stdout + result.stderr
    expected = re.search(r"Would install (\d+) packages", report)
    if not expected:
        raise ValueError("an empty environment and the original uv dry-run output are required")
    target = dict(re.findall(r"^ \+ ([a-zA-Z0-9_.-]+)==(\S+)", report, re.M))
    if len(target) != int(expected[1]):
        raise ValueError("incomplete offline resolution")
    tags = set(sys_tags())
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    options = {}
    for p in packages:
        if target.get(p["name"]) != p["version"]:
            continue
        sizes = [w["size"] for w in p.get("wheels", ())
                 if parse_wheel_filename(Path(w["url"]).name)[-1] & tags]
        if not sizes:
            raise ValueError("missing compatible wheel")
        options[p["name"]] = sizes
    if set(options) != set(target):
        raise ValueError("resolution does not match lock")
    return dict(dry_run_only=True, package_count=len(target),
                compressed_min_bytes=sum(min(v) for v in options.values()),
                compressed_max_bytes=sum(max(v) for v in options.values()),
                alternatives={k: v for k, v in options.items() if len(v) > 1},
                selected_versions={k: target[k] for k in ("torch", "mlx-cpu", "transformers", "tokenizers",
                                                          "safetensors", "numpy")})


if __name__ == "__main__":
    print(json.dumps(wheels(), sort_keys=True, indent=2))
