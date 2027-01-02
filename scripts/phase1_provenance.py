"""Optional public metadata check for proposed training sources and human wording.

Only call repository trees, file history, and dataset SHA/tag metadata.
No file contents, examples, rendered prompts, datasets or models.
"""
import argparse
import json
from urllib.parse import urlencode
import urllib.request

from tino.phase1_manifest import manifest, training_pins, TRAIN
from scripts.phase1_public_metadata import public_json


PS = "bigscience-workshop/promptsource"
NI = "allenai/natural-instructions"
TREC = "71abda9468f61a6634c9a7085c130290de20534a"
PROMPT_FILES = {
    "AG News": "ag_news", "TREC": "trec", "SST-5": "sst/default", "IMDB": "imdb",
    "Yelp reviews": "yelp_review_full", "Amazon reviews": "amazon_reviews_multi/en",
    "BANKING77": "banking77", "BoolQ": "super_glue/boolq", "DBpedia": "dbpedia_14", "MultiNLI": "multi_nli",
    "SNLI": "snli", "TabFact": "tab_fact/tab_fact", "SQuAD 2.0": "squad_v2", "QuAC": "quac",
    "Circa": "circa", "CosmosQA": "cosmos_qa", "Social IQa": "social_i_qa",
}
DEFINITION_FILES = {
    "Civil Comments": "task1720_civil_comments_toxicity_classification",
    "GoEmotions": "task889_goemotions_classification",
    "RuleTaker": "task966_ruletaker_fact_checking_based_on_given_context",
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected metadata redirect")


def _github(repo, query):
    client = urllib.request.build_opener(NoRedirect)
    with client.open(f"https://api.github.com/repos/{repo}/{query}", timeout=20) as r:
        return json.load(r)


def provenance():
    data = manifest()
    versions = data["templates"]
    trees, licenses = {}, {}
    for repo, rev in [*versions.items(), (PS, TREC)]:
        raw = _github(repo, f"git/trees/{rev}?recursive=1")
        if raw["truncated"]:
            raise ValueError("incomplete tree")
        files = {f["path"]: f["sha"] for f in raw["tree"] if f["type"] == "blob"}
        trees[repo, rev] = files
        if rev == versions[repo]:
            licenses[repo] = files["LICENSE"]

    def metadata(repo, rev, path):
        query = urlencode(dict(sha=rev, path=path, per_page=1))
        change = _github(repo, "commits?" + query)[0]
        return dict(repo=repo, revision=rev, path=path, blob=trees[repo, rev][path],
                    last_commit=change["sha"], changed=change["commit"]["committer"]["date"][:10])

    candidates = {}
    for source, name in PROMPT_FILES.items():
        candidates[source] = metadata(PS, TREC if source == "TREC" else versions[PS],
                                      f"promptsource/templates/{name}/templates.yaml")
    for source, name in DEFINITION_FILES.items():
        candidates[source] = metadata(NI, versions[NI], f"tasks/{name}.json")
    later = metadata(PS, versions[PS], candidates["TREC"]["path"])

    tags = {}
    for repo, rev in training_pins(data):
        meta, _ = public_json(f"api/datasets/{repo}/revision/{rev}?expand[]=sha&expand[]=tags")
        if meta["id"] != repo or meta["sha"] != rev:
            raise ValueError("unmatched training metadata")
        tags[repo] = sorted(t.removeprefix("license:") for t in meta["tags"] if t.startswith("license:"))
    training = {s["name"]: s for s in data["sources"] if set(s["roles"]) <= TRAIN}
    if not candidates.keys() <= training.keys():
        raise ValueError("review the wording inventory")
    return dict(scope="metadata only, no approval of templates or sources", license_blobs=licenses,
                candidate_files=candidates, trec_later_excluded=later,
                without_candidate_file=sorted(training.keys() - candidates.keys()),
                training_license_tags={k: tags[s["repo"]] for k, s in training.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-public-metadata", action="store_true", required=True)
    parser.parse_args()
    output = provenance()
    print(json.dumps(output, sort_keys=True, indent=2))
