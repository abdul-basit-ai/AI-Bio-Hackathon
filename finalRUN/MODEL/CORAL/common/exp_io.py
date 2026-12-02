import json, os, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN")
from MODEL.COMMON import registry, s3util

BASE = Path("/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL")


def to_yaml(d, ind=0):
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(" " * ind + f"{k}:")
            out.append(to_yaml(v, ind + 2))
        else:
            out.append(" " * ind + f"{k}: {json.dumps(v)}")
    return "\n".join(out)


def finish(exp_dir, exp_id, arch, hypothesis, split, seed, df, va, pv, m, mtr, rows, config, trainable, seconds,
           peak_mb, command, notes, extract_layers, adapted, readme_extra="", archive=True):
    exp_dir = Path(exp_dir)
    tag = f"{split}_seed{seed}"
    rdir = exp_dir / "results" / exp_id / tag
    rdir.mkdir(parents=True, exist_ok=True)
    m = dict(m)
    m["train_overall"] = mtr["overall"]
    m["trainable_params"] = trainable
    m["train_seconds"] = seconds
    m["peak_gpu_mb"] = peak_mb
    m["extracted_layers"] = extract_layers
    m["adapted_layers"] = adapted
    json.dump(m, open(rdir / "metrics.json", "w"), indent=2)
    pd.DataFrame({"row_id": df["row_id"].to_numpy()[va], "rbp": df["rbp"].to_numpy()[va],
                  "y": df["rscore"].to_numpy()[va], "pred": pv}).to_csv(rdir / "predictions_val.csv", index=False)
    pd.DataFrame(rows).to_csv(rdir / "training_log.csv", index=False)
    open(rdir / "config.yaml", "w").write(to_yaml(config) + "\n")
    open(rdir / "README.md", "w").write(
        f"# {exp_id} on split {split} seed {seed}\n\nHypothesis: {hypothesis}\n\nExtracted layers: {extract_layers}\n\n"
        f"Adapted layers: {adapted}\n\nTrainable parameters: {trainable}\n\n"
        f"Val spearman {m['overall']['spearman']:.4f}, macro per-protein spearman {m['macro_spearman']:.4f}, "
        f"val pearson {m['overall']['pearson']:.4f}, R2 {m['overall']['r2']:.4f}.\n\n"
        f"Reproduce:\n\n    {command}\n\n{readme_extra}\n")
    s3 = f"CORAL/{exp_id}/{tag}"
    status = "Upload pending"
    uri = ""
    manifest = {"exp_id": exp_id, "split": split, "seed": seed, "command": command, "files": sorted(os.listdir(rdir)),
                "s3_uri": f"s3://{s3util.BUCKET}/{s3util.PREFIX}/{s3}", "archive_status": status}
    json.dump(manifest, open(rdir / "artifacts_manifest.json", "w"), indent=2)
    extra = {"trainable_params": trainable, "train_seconds": round(seconds, 1), "peak_gpu_mb": peak_mb,
             "config": json.dumps(config)[:900], "local_path": str(rdir), "notes": notes}
    registry.from_metrics(exp_id, "CORAL", arch, hypothesis, split, seed, m, mtr, extra)
    if archive:
        r = s3util.archive(rdir, s3)
        status = "Archived to S3" if r["ok"] else "Upload failed"
        uri = r["uri"]
        manifest["archive_status"] = status
        manifest["s3_uri"] = uri
        json.dump(manifest, open(rdir / "artifacts_manifest.json", "w"), indent=2)
        s3util.archive(rdir, s3)
        extra.update({"archive_status": status, "s3_uri": uri})
        registry.from_metrics(exp_id, "CORAL", arch, hypothesis, split, seed, m, mtr, extra)
    return m
