"""Reference contracts for the matched study. No data, training or model entry point."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
import re
import unicodedata

import numpy as np

from .phase1_manifest import MANIFEST_HASH, PAIR, ROOT, manifest, training_pins


CONFIG_DIGESTS = {
    PAIR[0]: "778102ed6dca61fe4258ca87cd302927cc991c239d218e57f33ae272d7324b38",
    PAIR[1]: "ec4f78721115f23848f9e393983729f416fb39f12912e9cd1903d2976fa70e3a",
}


def metadata_check(snapshot):
    data = manifest()
    if snapshot["manifest_sha256"] != MANIFEST_HASH:
        raise ValueError("snapshot belongs to another manifest")
    actual = sorted((x["repo"], x["revision"], x["status"]) for x in snapshot["training_revisions"])
    if actual != [(repo, rev, "match") for repo, rev in training_pins(data)]:
        raise ValueError("incomplete or unmatched public training metadata")
    pair = snapshot["pair"]
    revisions = {m["repo"]: m["revision"] for m in data["models"]}
    if set(pair) != set(PAIR):
        raise ValueError("wrong model set")
    fields = dict(hidden_size=1024, intermediate_size=2624, num_hidden_layers=28, num_attention_heads=16,
                  vocab_size=50368, local_attention=128, global_attn_every_n_layers=3,
                  attention_bias=False, mlp_bias=False, norm_bias=False, pad_token_id=50283,
                  max_position_embeddings=7999)
    for repo, kind, causal in zip(PAIR, ("modernbert", "modernbert-decoder"), (False, True)):
        record = pair[repo]
        if record["revision"] != revisions[repo] or record["config_sha256"] != CONFIG_DIGESTS[repo]:
            raise ValueError("unverified config")
        if record["fields"] != dict(fields, model_type=kind, is_causal=causal):
            raise ValueError("check the projection assumptions again")
    return fields


def parameter_counts(snapshot=None):
    if snapshot is None:
        snapshot = json.loads((ROOT / "research/artifacts/public-pins.json").read_text())
    fields = metadata_check(snapshot)
    d, f, layers = (fields[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    rank, head_width = 16, 256
    common = {"attn.Wo": (d, d), "mlp.Wi": (d, 2*f), "mlp.Wo": (f, d)}
    fused = {"attn.Wqkv": (d, 3*d)}
    split = {f"attn.{k}_proj": (d, d) for k in "qkv"}

    def count(projections):
        return layers * rank * sum(a + b for a, b in (common | projections).values())

    matched, naive = count(split), count(fused)
    head = 2 * (d + 1) * head_width
    return dict(rank=rank, layers=layers, head_width=head_width, fused_encoder=naive,
                split_encoder=matched, decoder=matched, shortfall=matched-naive, head=head,
                trainable_each=matched+head, fp32_params_grad_two_moments_bytes=16*(matched+head))


def grouped_update(x, a, b):
    """Three independent low-rank updates, concatenated in Q,K,V order."""
    if (x.ndim != 2 or a.ndim != 3 or b.ndim != 3 or a.shape[0] != 3 or
            a.shape[1] != x.shape[1] or b.shape != (3, a.shape[2], x.shape[1])):
        raise ValueError("QKV update shape")
    return np.einsum("ni,gir,gro->ngo", x, a, b).reshape(len(x), -1)


def token_mask(lengths):
    if not lengths or any(type(n) is not int or not 1 <= n <= 1024 for n in lengths):
        raise ValueError("invalid unpadded length")
    return np.arange(max(lengths))[None, :] < np.asarray(lengths)[:, None]


def validate_lengths(expected, measurements):
    """Require pre-truncation (total length, truncated) on every declared rendering path."""
    if not expected or set(measurements) != set(expected):
        raise ValueError("missing or extra rendering path")
    for length, truncated in measurements.values():
        if type(length) is not int or not 1 <= length <= 1024 or truncated is not False:
            raise ValueError("truncated, empty or overlength row")


def normalized_fingerprints(text):
    """Candidate content-only overlap signal. Never supply shared template boilerplate."""
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    if not words:
        raise ValueError("empty content")

    def digest(seq):
        return sha256(" ".join(seq).encode("utf8")).hexdigest()

    return digest(words), frozenset(digest(words[i:i + 13]) for i in range(len(words) - 12))


@dataclass(frozen=True)
class Item:
    uid: str
    document: str                 # Global group, not a row number
    source: str
    prompt: str                   # Fingerprint of the rendered stem
    options: tuple                # Ordered (semantic id, rendered fingerprint) pairs
    gold: str
    content: str                  # Fingerprint of content without boilerplate
    shingles: frozenset           # Content-only 13-word fingerprints

    @property
    def keys(self):
        return tuple(k for k, _ in self.options)

    def __post_init__(self):
        if not 2 <= len(self.options) <= 20:
            raise ValueError("invalid option count")
        keys, values = zip(*self.options)
        if any(not isinstance(x, str) or not x.strip() for x in
               (self.uid, self.document, self.source, self.prompt, self.content, *self.shingles, *keys, *values)):
            raise ValueError("missing identity")
        if len(set(keys)) != len(keys) or len(set(values)) != len(values) or self.gold not in keys:
            raise ValueError("ambiguous choice or unknown target")


def index(items):
    rows = {}
    for item in items:
        if item.uid in rows:
            raise ValueError("duplicate item")
        rows[item.uid] = item
    if not rows:
        raise ValueError("empty draw")
    return rows


def paired_draw(left, right):
    a, b = index(left), index(right)
    if tuple(a) != tuple(b) or a != b:
        raise ValueError("unpaired IDs, draw order or rendered items")
    return len(a)


def disjoint(*splits):
    """No item, document, normalized content or 13-word overlap between splits."""
    seen = set()
    for items in splits:
        local = set()
        for item in index(items).values():
            local.update((("uid", item.uid), ("document", item.document), ("content", item.content)))
            local.update(("13", h) for h in item.shingles)
        if seen & local:
            raise ValueError("overlapping splits")
        seen.update(local)


def ordered_values(keys, entries, *, probabilities=False):
    """Translate semantic IDs to a presentation order. Duplicate entries must remain detectable."""
    entries = tuple(entries)
    labels = [k for k, _ in entries]
    if len(keys) != len(set(keys)) or len(labels) != len(set(labels)) or set(labels) != set(keys):
        raise ValueError("missing, extra or duplicate answer ID")
    lookup = dict(entries)
    values = tuple(lookup[k] for k in keys)
    if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError("nonfinite or nonnumeric score")
    if probabilities and (not all(0 <= x <= 1 for x in values) or abs(math.fsum(values) - 1) > 1e-6):
        raise ValueError("invalid probability vector")
    return values


@lru_cache(maxsize=1)
def teacher_revision():
    return next(m["revision"] for m in manifest()["models"] if m["repo"] == "Qwen/Qwen3-4B-Instruct-2507")


def item_identity(item):
    return (item.uid, item.document, item.source, item.prompt, item.options, item.gold, item.content,
            sorted(item.shingles))


def _binding(item, revision, scores):
    fields = (item_identity(item), revision, scores)
    return sha256(json.dumps(fields, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class TeacherRecord:
    original: Item
    revision: str
    scores: tuple
    binding: str

    @classmethod
    def capture(cls, item, revision, scores):
        scores = tuple(scores)
        ordered_values(item.keys, scores, probabilities=True)
        return cls(item, revision, scores, _binding(item, revision, scores))


def teacher_vector(item, record):
    original = record.original
    if record.revision != teacher_revision() or record.binding != _binding(original, record.revision, record.scores):
        raise ValueError("changed teacher revision or record")
    if (item.uid != original.uid or item.prompt != original.prompt or item.document != original.document or
            item.gold != original.gold or item.source != original.source or item.content != original.content or
            item.shingles != original.shingles or dict(item.options) != dict(original.options)):
        raise ValueError("teacher belongs to a different item")
    return ordered_values(item.keys, record.scores, probabilities=True)


def teacher_batch(items, records):
    """Require complete probability coverage in a quarter-teacher arm."""
    draw = index(items)
    labels = {}
    for record in records:
        uid = record.original.uid
        if uid in labels or uid not in draw:
            raise ValueError("duplicate or unexpected teacher record")
        labels[uid] = teacher_vector(draw[uid], record)
    if labels.keys() != draw.keys():
        raise ValueError("missing teacher record")
    return tuple(labels[uid] for uid in draw)
