import sys

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from omni_lib import *


def register_dir(resdir, exp_id, arch, hypothesis, split, seed, config, status="Completed", notes="", rel=None):
    resdir = Path(resdir)
    r = json.loads((resdir / "metrics.json").read_text())
    rel = rel or f"OMNI/{exp_id}/{split}_seed{seed}"
    trm = r.get("train")
    extra = {"trainable_params": r.get("trainable_params", ""), "train_seconds": round(r.get("train_seconds", 0), 1),
             "peak_gpu_mb": round(r["peak_gpu_mb"]) if r.get("peak_gpu_mb") else "", "config": config, "local_path": str(resdir),
             "notes": notes, "status": status}
    registry.from_metrics(exp_id, "OMNI", arch, hypothesis, split, seed, r["val"], trm, extra)
    manifest = {"exp_id": exp_id, "split": split, "seed": seed, "files": sorted(p.name for p in resdir.iterdir() if p.is_file()),
                "s3_prefix": f"s3://{s3util.BUCKET}/{s3util.PREFIX}/{rel}", "local": str(resdir), "split_fingerprint": r.get("split")}
    (resdir / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=1))
    a = s3util.archive(str(resdir), rel)
    manifest["archive"] = {"ok": a["ok"], "uri": a["uri"]}
    (resdir / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=1))
    a = s3util.archive(str(resdir), rel)
    row = {"exp_id": exp_id, "split": split, "seed": seed}
    reg_rows = registry._read()
    cur = [x for x in reg_rows if (x["exp_id"], x["split"], x["seed"]) == (exp_id, split, str(seed))][0]
    cur["archive_status"] = "Archived to S3" if a["ok"] else "Upload failed"
    cur["s3_uri"] = a["uri"]
    registry.log(cur)
    return a
