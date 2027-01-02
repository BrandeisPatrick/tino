"""Local checks for public research records, in addition to scripts/check_repo.py."""
import json
from pathlib import Path
import re

from scripts.check_repo import PRIVATE, versions

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
LEDGER = "research/records/runs.jsonl"


def check():
    for file in RESEARCH.rglob("*"):
        if not file.is_file():
            continue
        if file.is_symlink() or file.suffix not in {".md", ".json", ".jsonl"}:
            raise ValueError(f"unreviewed file type in {file.relative_to(ROOT)}")
        data = file.read_text()
        for pattern, what in PRIVATE:
            if re.search(pattern, data):
                raise ValueError(f"possible {what} in {file.relative_to(ROOT)}")
        if file.suffix == ".json":
            json.loads(data)
        if file.suffix == ".md":
            for target in re.findall(r"\]\(([^)\s]+)\)", data):
                if target.startswith(("https://", "#")):
                    continue
                path = (file.parent / target.split("#")[0]).resolve()
                if not path.is_relative_to(ROOT) or not path.exists():
                    raise ValueError(f"broken or unsafe link in {file.relative_to(ROOT)}")
    previous = b""
    for revision, contents in versions(LEDGER):
        if not contents.startswith(previous):
            raise ValueError(f"ledger history changed at {revision}")
        previous = contents
    entries = [json.loads(line) for line in (ROOT / LEDGER).read_text().splitlines()]
    if not entries or len({e["id"] for e in entries}) != len(entries):
        raise ValueError("empty ledger or duplicate attempt")
    for entry in entries:
        if "evidence" in entry and not (RESEARCH / entry["evidence"]).is_file():
            raise ValueError("missing attempt evidence")
    print(f"Research records checked, {len(entries)} ledger entries.")


if __name__ == "__main__":
    check()
