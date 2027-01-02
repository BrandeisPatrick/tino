"""Read the existing lock and source metadata. No dataset readers or model imports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_HASH = "a974fe5f01617b0ef1ced89ed0f9678f876151f37970b744f6db49a86aa7e19f"
TRAIN = frozenset({"usual10", "varied22"})
HELD = frozenset({"open_test", "locked_test"})
PAIR = ("jhu-clsp/ettin-encoder-400m", "jhu-clsp/ettin-decoder-400m")
OWNER_TEMPLATES = ("CFPB complaints", "HelpSteer2", "HelpSteer3", "LEDGAR")


def manifest():
    raw = (ROOT / "plan/sources.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_HASH:
        raise ValueError("review the source lock before using a different manifest")
    data = json.loads(raw)
    audit(data)
    return data


def rights_flag(words):
    """Triage only, following scripts/build_handover.py. Never grants permission."""
    w = words.lower()
    if "none usable" in w:
        return "none stated"
    if "-nc" in w:
        return "non-commercial"
    if any(x in w for x in ("unknown", "other", "yelp", "uploader", "mixed", "by-sa in the link", "blank")):
        return "unclear"
    return "share-alike" if "-sa" in w else "free" if re.match(r"(mit|apache|cc0|cc-by)", w) else "unclear"


def training_pins(data):
    return sorted({(s["repo"], s["revision"]) for s in data["sources"]
                   if set(s["roles"]) and set(s["roles"]) <= TRAIN})


def audit(data):
    """Validate logical partitions, not row independence or downstream terms."""
    rows, models, templates = data["sources"], data["models"], data["templates"]
    names, partitions, roles = set(), set(), {role: set() for role in TRAIN | HELD}
    repos = {}
    for entry in rows + models + [dict(repo=k, revision=v) for k, v in templates.items()]:
        repo, rev = entry["repo"], entry["revision"]
        if not re.fullmatch(r"(?:github:)?[\w.-]+/[\w.-]+", repo) or not re.fullmatch("[a-f0-9]{40}", rev):
            raise ValueError("unpinned repository")
        if repos.setdefault(repo, rev) != rev:
            raise ValueError("conflicting revisions")
    for s in rows:
        name = s["name"]
        partition = (s["repo"], s.get("part"))
        if not name or name in names or partition in partitions or not s["licence_stated"].strip():
            raise ValueError("missing metadata or repeated name/partition")
        r = set(s["roles"])
        if not r or len(r) != len(s["roles"]) or not (r <= TRAIN or (len(r) == 1 and r <= HELD)):
            raise ValueError("invalid source roles")
        if r <= TRAIN and s["repo"].startswith("github:"):
            raise ValueError("training pin outside the supported metadata provider")
        if r <= TRAIN and rights_flag(s["licence_stated"]) == "non-commercial":
            raise ValueError("research-test-only source in training")
        for role in r:
            roles[role].add(name)
        names.add(name)
        partitions.add(partition)
    if {k: len(v) for k, v in roles.items()} != dict(usual10=10, varied22=22, open_test=8, locked_test=8):
        raise ValueError("source counts changed")
    shared = roles["usual10"] & roles["varied22"]
    training = roles["usual10"] | roles["varied22"]
    if shared != {"BANKING77", "BoolQ", "DBpedia", "MultiNLI"} or not set(OWNER_TEMPLATES) <= training:
        raise ValueError("source composition changed")
    if len(models) != 17 or len({m["repo"] for m in models}) != 17 or len(templates) != 3:
        raise ValueError("model or template inventory changed")
    if not set(PAIR) <= {m["repo"] for m in models}:
        raise ValueError("matched pair missing")
    flags = {s["name"]: rights_flag(s["licence_stated"]) for s in rows}
    # The historical handover applies one additional evidence rule for PAWS.
    historical = flags.copy()
    checks = json.loads((ROOT / "docs/review/data_check.json").read_text())
    for row in checks:
        if row["name"] in historical and "freely used for any purpose" in row["licence_words"].lower():
            historical[row["name"]] = "free"
    flagged = {k: v for k, v in flags.items() if k in training}
    return dict(sources=len(rows), roles={k: len(v) for k, v in sorted(roles.items())},
                all_manifest_rights=dict(sorted(Counter(flags.values()).items())),
                all_historical_rights=dict(sorted(Counter(historical.values()).items())),
                historical_adjustments=sorted(k for k in flags if flags[k] != historical[k]),
                training_sources=len(training), shared_training_sources=sorted(shared),
                training_pins=len(training_pins(data)), training_rights=dict(sorted(Counter(flagged.values()).items())),
                training_rights_attention=sorted(n for n, flag in flagged.items() if flag in {"none stated", "unclear"}),
                templates_needed=list(OWNER_TEMPLATES), model_revisions=len(models), template_revisions=len(templates),
                required_human_inspections=3 * len(rows), eligibility="unverified", examples_read=0)
