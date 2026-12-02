import hashlib
import json

from gc_common import ROOT, V1, RAW, MANIFESTS


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


cfg = json.load(open(V1 / "split_config.json"))
fin = json.load(open(ROOT / "MODEL" / "RESULTS" / "final_evaluation_manifest.json"))
print("seed", cfg["seed"], "version", cfg["version"], "n_rows", cfg["n_rows"], "n_sequences", cfg["n_sequences"])
print("locked_at_utc", fin["locked_at_utc"])
bad = 0
for name in ["interactions.csv", "RBPs.csv"]:
    h = sha(RAW / name)
    ok = h == cfg["fingerprints"][name]["sha256"]
    bad += not ok
    print("raw", name, h, "match_config", ok)
print("interactions match final manifest", sha(RAW / "interactions.csv") == fin["interactions_sha256"])
for m in MANIFESTS:
    h = sha(V1 / "manifests" / f"{m}.csv")
    ok1 = h == cfg["manifest_sha256"][m]
    ok2 = h == fin["split_manifest_sha256"][f"manifests/{m}.csv"]
    bad += (not ok1) + (not ok2)
    print("manifest", m, h, "match_config", ok1, "match_locked_manifest", ok2)
for name in ["sequence_table.csv", "split_config.json"]:
    h = sha(V1 / name)
    ok = h == fin["split_manifest_sha256"][name]
    bad += not ok
    print("file", name, h, "match_locked_manifest", ok)
print("MISMATCHES", bad)
