"""Deterministic local readiness report. No network, training data, model or external writes."""
import json

from tino.phase1_manifest import audit, manifest
from tino.phase1_pair import parameter_counts


def report():
    return {"sources": audit(manifest()), "matched_pair": parameter_counts()}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
