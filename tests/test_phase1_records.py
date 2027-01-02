"""Check saved, public readiness evidence without network access or a second random draw."""
import json
import unittest

from scripts.phase1_check import report
from scripts.phase1_measure import N, SEED, wilson
from tino.phase1_manifest import manifest, ROOT, TRAIN, OWNER_TEMPLATES
from tino.phase1_measurement import allocation, static_resources


def recorded(name):
    return json.loads((ROOT / "research/artifacts" / (name + ".json")).read_text())


class Evidence(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(report(), recorded("implementation"))
        data, records = manifest(), recorded("provenance")
        names = {s["name"] for s in data["sources"] if set(s["roles"]) <= TRAIN}
        files = records["candidate_files"]
        self.assertEqual(set(records["training_license_tags"]), names)
        self.assertEqual(set(records["license_blobs"]), set(data["templates"]))
        self.assertEqual(set(records["without_candidate_file"]), names-files.keys())
        self.assertTrue(set(OWNER_TEMPLATES) <= names-files.keys())
        self.assertEqual(len(files), 20)
        self.assertTrue(files.keys() <= names)
        for name, row in files.items():
            self.assertTrue(row["changed"] < "2023-03-14")
            self.assertRegex(row["blob"], r"^[0-9a-f]{40}$")
            if name != "TREC":
                self.assertEqual(row["revision"], data["templates"][row["repo"]])
        trec = files["TREC"]
        self.assertTrue(trec["revision"].startswith("71abda9"))
        self.assertNotEqual(trec["blob"], records["trec_later_excluded"]["blob"])
        self.assertEqual(records["trec_later_excluded"]["changed"], "2023-06-01")

    def test_sensitivity_record(self):
        artifact = recorded("feasibility")
        self.assertEqual(artifact["allocation"], allocation())
        self.assertEqual(artifact["resources"], static_resources())
        sim = artifact["diagnostic"]
        self.assertEqual((sim["seed"], sim["trials_per_condition"], sim["scalar_decisions_checked"]), (SEED, N, N*12))
        pairs = [(x["gap"], x["between_source_sd"]) for x in sim["scenarios"]]
        self.assertEqual(pairs, [(gap, sd) for gap in (0, 3) for sd in (0, 3, 8)])
        for cell in sim["scenarios"]:
            if cell["between_source_sd"] == 0:
                self.assertEqual(cell["fixed_eight"], cell["population"])
            for mode in ("fixed_eight", "population"):
                y = cell[mode]
                self.assertEqual(y["positive"]["count"] + y["negative"]["count"], y["either"]["count"])
                for part in y.values():
                    self.assertEqual(wilson(part["count"], N), part)

    def test_only_local_attempts_in_this_snapshot(self):
        ledger = (ROOT / "research/records/runs.jsonl").read_text().splitlines()
        attempts = {item["id"]: item for item in map(json.loads, ledger)}
        for key in ("D01", "I00", "I01", "I02", "I03", "I04", "E01", "E02", "E03", "E04", "E05",
                    "M00", "M01", "M02", "M03"):
            self.assertFalse(attempts[key]["paid"])
            self.assertEqual(attempts[key]["model_runs"], 0)
        self.assertEqual(attempts["E02"]["status"], "legacy_fit_disagreement_held")
