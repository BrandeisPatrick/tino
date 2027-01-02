"""Explicit public pin check. Fetch only revision metadata and two small configs.

No implicit credentials, cookies, cross-host redirects, dataset files or weights.
The normal local checks use the recorded snapshot instead of the network.
"""
import argparse
from hashlib import sha256
import json
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from tino.phase1_manifest import manifest, MANIFEST_HASH, PAIR, training_pins


class PublicOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        if (u.scheme != "https" or u.netloc != "huggingface.co"
                or not u.path.endswith(("/config.json", "/tokenizer_config.json"))):
            raise ValueError("unexpected metadata redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def public_json(path):
    client = urllib.request.build_opener(PublicOnly)
    limit = 32768 if path.endswith("/tokenizer_config.json") else 16384
    with client.open("https://huggingface.co/" + path, timeout=15) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("unexpected metadata length")
    return json.loads(raw), sha256(raw).hexdigest()


def pair_files():
    """Public file metadata and tokenization settings only. Do not request file contents of weights or vocabularies."""
    records = {}
    for m in manifest()["models"]:
        repo, rev = m["repo"], m["revision"]
        if repo not in PAIR:
            continue
        tree, _ = public_json(f"api/models/{repo}/tree/{rev}?recursive=false&expand=false")
        config, digest = public_json(f"{repo}/raw/{rev}/tokenizer_config.json")
        files = {f["path"]: dict(bytes=f["size"], oid=f.get("lfs", {}).get("oid", f["oid"]))
                 for f in tree if f["path"].endswith((".json", ".bin", ".safetensors"))}
        keys = ("tokenizer_class", "model_max_length", "bos_token", "eos_token", "add_bos_token",
                "add_prefix_space", "pad_token", "is_causal")
        reserved = {t["content"]: int(idx) for idx, t in config["added_tokens_decoder"].items()
                    if t["content"] in {f"[unused{i}]" for i in range(5)}}
        records[repo] = dict(revision=rev, files=files, wrapper_sha256=digest, reserved=reserved,
                             fields={key: config.get(key) for key in keys})
    return records


def snapshot():
    data = manifest()
    results = []
    for repo, rev in training_pins(data):
        try:
            meta, _ = public_json(f"api/datasets/{repo}/revision/{rev}?expand[]=sha")
            status = "match" if meta.get("id") == repo and meta.get("sha") == rev else "mismatch"
        except urllib.error.HTTPError as exc:
            status = f"http_{exc.code}"
        except (OSError, ValueError):
            status = "unverified"
        results.append(dict(repo=repo, revision=rev, status=status))
    configs = {}
    revisions = {m["repo"]: m["revision"] for m in data["models"]}
    for repo in PAIR:
        rev = revisions[repo]
        config, digest = public_json(f"{repo}/raw/{rev}/config.json")
        keys = ("model_type", "is_causal", "hidden_size", "intermediate_size", "num_attention_heads",
                "num_hidden_layers", "vocab_size", "global_attn_every_n_layers", "local_attention",
                "attention_bias", "mlp_bias", "norm_bias", "pad_token_id", "max_position_embeddings")
        configs[repo] = dict(revision=rev, config_sha256=digest, fields={k: config[k] for k in keys})
    return dict(manifest_sha256=MANIFEST_HASH, training_revisions=results, pair=configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-public-pins", action="store_true")
    mode.add_argument("--pair-file-metadata", action="store_true")
    args = parser.parse_args()
    output = snapshot() if args.verify_public_pins else pair_files()
    print(json.dumps(output, sort_keys=True, indent=2))
    if args.verify_public_pins and any(row["status"] != "match" for row in output["training_revisions"]):
        raise SystemExit(1)
