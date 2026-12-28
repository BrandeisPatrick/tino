"""Flag drift in this repository: edited locked pages, edited logs, missing parts of a checkpoint page, private details,
broken links. Standard library only, no network, seconds. GitHub runs it on every push (.github/workflows/check-repo.yml).

    python3 scripts/check_repo.py                                     # check; exit code 1 if something is flagged
    python3 scripts/check_repo.py --lock PATH --words "Patrick's words"  # after Patrick's yes: lock a page, or its new version

It cannot know whether Patrick agreed. It makes every change to a locked page visible: the page needs a new version number,
the old version must be kept in plan/old/, and log/decisions.md must name the new version.
"""
import argparse, glob, hashlib, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCKS = "plan/locks.json"
LOGS = ["log/journal.md", "log/decisions.md", "log/runs.md"]
PARTS = ["Question", "Prediction", "Test", "Pass rule", "Result", "Decision", "Next"]
RENAMED = {"plan/goal.md": "plan/GOAL.md", "plan/design.md": "plan/DESIGN.md"}  # December 28, 2026; no word changed
EMPTY = "Empty until run."
PRIVATE = [(r"[$€£]\s?\d", "an amount of money"), (r"[\w.+-]+@[\w-]+\.[a-z]{2,}", "an email address"),
           (r"claude\.ai/(?:artifact|code|chat|share)", "a private page link"),
           (r"\b(?:hf_|ghp_|github_pat_|sk-|rpa_)[A-Za-z0-9_-]{16,}", "a key")]
flags = []


def flag(msg):
    flags.append(msg)


def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def read(path):
    p = os.path.join(ROOT, path)
    return open(p, "rb").read() if os.path.exists(p) else None


def versions(path):
    """Every committed version of a file, oldest first, then the one on disk."""
    out = []
    for name in [old for old, new in RENAMED.items() if new == path] + [path]:
        commits = (git("log", "--reverse", "--format=%H", "--", name) or b"").decode().split()
        out += [(c[:7], git("show", f"{c}:{name}")) for c in commits]
    return [(c, t) for c, t in out if t is not None] + [("on disk", read(path) or b"")]


def locked_part(path, text):
    """A checkpoint page is locked from Question to Pass rule; its result is filled in later. Other pages are locked whole."""
    if path.startswith("checkpoints/"):
        a, b = text.find(b"## Question\n"), text.find(b"\n## Result\n")
        return text[a:b] if 0 <= a < b else text
    return text


def sha(path, text):
    """The two renamed files count under their old names, so the checksums of December 28 still prove that no word changed."""
    return hashlib.sha256(re.sub(rb"\b(GOAL|DESIGN)\.md\b", lambda m: m[0].lower(), locked_part(path, text))).hexdigest()


def old_path(path, version):
    stem, ext = os.path.splitext(os.path.basename(path))
    return f"plan/old/{'checkpoint-' if path.startswith('checkpoints/') else ''}{stem.lower()}-v{version}{ext}"


def check_locks():
    pages = json.loads(read(LOCKS))["pages"]
    decisions = (read("log/decisions.md") or b"").decode()
    seen = {}  # (path, version) -> sha, over the whole history of the lock file
    for commit, text in versions(LOCKS):
        for p in json.loads(text)["pages"]:
            p["path"] = RENAMED.get(p["path"], p["path"])
            first = seen.setdefault((p["path"], p["version"]), p["sha256"])
            if first != p["sha256"] and commit == "on disk":
                flag(f"{LOCKS}: {p['path']} v{p['version']} was locked before with other content. A change needs a new version.")
    now = {p["path"]: p for p in pages}
    for (path, version), digest in seen.items():
        if path not in now:
            flag(f"{path}: was locked and is gone from {LOCKS}.")
        elif version < now[path]["version"]:
            old = read(old_path(path, version))
            if old is None or sha(path, old) != digest:
                flag(f"{path}: version {version} is not kept unchanged as {old_path(path, version)}.")
        elif version > now[path]["version"]:
            flag(f"{path}: went back from version {version} to {now[path]['version']}.")
    for path, p in now.items():
        text = read(path)
        if text is None:
            flag(f"{path}: locked page is missing.")
        elif sha(path, text) != p["sha256"]:
            flag(f"{path}: LOCKED PAGE EDITED. Only Patrick changes it. Undo the edit, or ask Patrick and write a new version.")
        names = [path] + [old for old, new in RENAMED.items() if new == path]
        if not any(f"{name} v{p['version']}" in decisions for name in names):
            flag(f"log/decisions.md: no entry names \"{path} v{p['version']}\" with Patrick's words.")
    return now


def check_logs():
    for path in LOGS:
        good = None
        for commit, text in versions(path):
            if good is None or text.startswith(good):
                good = text
            elif commit == "on disk":
                k = next((i for i, (a, b) in enumerate(zip(good, text)) if a != b), min(len(good), len(text)))
                flag(f"{path}: an old entry was changed or removed, near line {good[:k].count(b'%c' % 10) + 1}. Put it back and add a new entry at the end.")


def check_checkpoints(locked):
    pages = sorted(os.path.relpath(p, ROOT) for p in glob.glob(f"{ROOT}/checkpoints/[0-9]*.md"))
    for path in pages:
        text = read(path).decode()
        heads = re.findall(r"^## (.+)$", text, re.M)
        if heads != PARTS:
            flag(f"{path}: needs these parts, in this order: {', '.join(PARTS)}.")
            continue
        m = re.search(r"\*\*Status: (proposed|approved|running|done|dropped)\.\*\*", text)
        if not m:
            flag(f"{path}: needs a status: proposed, approved, running, done or dropped.")
        elif m[1] in ("approved", "running", "done") and path not in locked:
            flag(f"{path}: is {m[1]}, but its pass rule is not locked.")
        elif m[1] == "proposed" and path in locked:
            flag(f"{path}: is locked, but still says proposed.")
        result = text.split("\n## Result\n")[1].split("\n## ")[0].strip()
        if path not in locked and result != EMPTY:
            flag(f"{path}: has a result, but its pass rule was never locked.")


def check_text():
    ours = ["AGENTS.md", "CLAUDE.md", "HANDOFF.md", "README.md", "README_zh.md", "paper/README.md", ".claude/skills/research/SKILL.md"]
    ours += [os.path.relpath(p, ROOT) for d in ("plan", "plan/old", "checkpoints", "log", "work") for p in glob.glob(f"{ROOT}/{d}/*.*") if os.path.isfile(p)]
    for path in ours:
        for n, line in enumerate((read(path) or b"").decode(errors="replace").splitlines(), 1):
            for pattern, what in PRIVATE:
                if re.search(pattern, line):
                    flag(f"{path}:{n}: looks like {what}. This repository is public.")
    docs = [p for p in ours if p.endswith(".md")] + [os.path.relpath(p, ROOT) for p in glob.glob(f"{ROOT}/docs/**/*.md", recursive=True)]
    for path in docs:
        if path.startswith(("log/", "plan/old/")):  # never edited, so a link that breaks later cannot be repaired there
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", (read(path) or b"").decode()):
            if re.match(r"[a-z]+:|#", target):
                continue
            if not os.path.exists(os.path.normpath(os.path.join(ROOT, os.path.dirname(path), target.split("#")[0]))):
                flag(f"{path}: broken link to {target}.")


def lock(path, words):
    data = json.loads(read(LOCKS)) if read(LOCKS) else {"about": "", "pages": []}
    text, entry = read(path), next((p for p in data["pages"] if p["path"] == path), None)
    if entry and sha(path, text) == entry["sha256"]:
        raise SystemExit(f"{path} is unchanged since version {entry['version']}.")
    if entry:
        old = next((t for _, t in reversed(versions(path)) if sha(path, t) == entry["sha256"]), None)
        if old is None:
            raise SystemExit("The locked version is not in git history here. Run: git fetch --unshallow")
        open(os.path.join(ROOT, old_path(path, entry["version"])), "wb").write(old)
    else:
        entry = {"path": path, "version": 0}
        data["pages"].append(entry)
    entry.update(version=entry["version"] + 1, date=time.strftime("%Y-%m-%d"), words=words, sha256=sha(path, text))
    open(os.path.join(ROOT, LOCKS), "w").write(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"Locked {path} v{entry['version']}. Now add a row to log/decisions.md that names \"{path} v{entry['version']}\" with Patrick's words.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", metavar="PATH")
    ap.add_argument("--words")
    a = ap.parse_args()
    if a.lock:
        if not a.words:
            raise SystemExit("--lock needs --words: Patrick's own words of approval.")
        lock(a.lock, a.words)
        sys.exit()
    if (git("rev-parse", "--is-shallow-repository") or b"").strip() == b"true":
        print("Note: shallow clone, so older history is not checked. Run: git fetch --unshallow")
    check_logs()
    check_checkpoints(check_locks())
    check_text()
    for f in flags:
        print(f"::error::{f}" if os.environ.get("GITHUB_ACTIONS") else f"FLAG  {f}")
    print(f"{len(flags)} flagged." if flags else "All clear: locked pages, logs, checkpoints, private details, links.")
    sys.exit(bool(flags))
