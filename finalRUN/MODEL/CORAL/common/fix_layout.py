import csv, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN")
from MODEL.COMMON import registry, s3util
BASE = Path("/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL")
def folder(e):
    if "A1_" in e: return "frozen"
    if "A2_" in e: return "frozen_intermediate"
    if "A3_" in e: return "intermediate"
    if "lora" in e: return "lora"
    return "deep_intermediate"
for d in ["frozen", "frozen_intermediate", "intermediate", "deep_intermediate", "lora"]:
    r = BASE / d / "results"
    if r.exists():
        for p in r.iterdir():
            if p.is_dir() and not p.name.startswith("CORAL"):
                shutil.rmtree(p)
for row in registry._read():
    if row["family"] != "CORAL" or not row["exp_id"].startswith("CORAL_") or not row["s3_uri"]:
        continue
    tag = f"{row['split']}_seed{row['seed']}"
    dest = BASE / folder(row["exp_id"]) / "results" / row["exp_id"] / tag
    dest.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["aws", "s3", "sync", row["s3_uri"], str(dest), "--only-show-errors"]).returncode
    row["local_path"] = str(dest)
    registry.log(row)
    print(row["exp_id"], tag, rc)
