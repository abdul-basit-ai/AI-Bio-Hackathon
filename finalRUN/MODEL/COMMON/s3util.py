import json
import subprocess
from pathlib import Path

BUCKET = "interfacehack-a51-905180523122-us-west-2"
PREFIX = "finalRUN/MODEL"


def _run(args):
    return subprocess.run(args, capture_output=True, text=True)


def archive(local_dir, rel, exclude=None):
    local = Path(local_dir)
    dest = f"s3://{BUCKET}/{PREFIX}/{rel}"
    cmd = ["aws", "s3", "sync", str(local), dest, "--only-show-errors"]
    for e in exclude or []:
        cmd += ["--exclude", e]
    r = _run(cmd)
    if r.returncode != 0:
        return {"ok": False, "uri": dest, "err": r.stderr[-400:]}
    ls = _run(["aws", "s3", "ls", dest + "/", "--recursive"])
    remote = {}
    for line in ls.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            remote[parts[3].split("/", len(PREFIX.split("/")) + len(rel.split("/")))[-1]] = int(parts[2])
    missing = []
    for p in local.rglob("*"):
        if p.is_file():
            if any(p.match(e) for e in (exclude or [])):
                continue
            key = str(p.relative_to(local))
            if remote.get(key) != p.stat().st_size:
                missing.append(key)
    return {"ok": not missing, "uri": dest, "missing": missing[:10], "n_remote": len(remote)}


def restore_check(rel, tmp="/tmp/restore_check"):
    dest = f"s3://{BUCKET}/{PREFIX}/{rel}"
    r = _run(["aws", "s3", "sync", dest, tmp, "--only-show-errors"])
    return r.returncode == 0
