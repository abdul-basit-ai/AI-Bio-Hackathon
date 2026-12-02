import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core


def pooled_vectors(run_dir, row_ids=None, device="cuda", bs=1024):
    run_dir = Path(run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    assert cfg["family"] == "GNN"
    metrics = json.load(open(run_dir / "results" / "metrics.json"))
    st = metrics["dist_stats"]["all"]
    d, T = core.get_tensors()
    model = core.build_model(cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    if row_ids is None:
        row_ids = np.arange(len(d))
    idx = torch.as_tensor(np.asarray(row_ids), dtype=torch.long)
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = core.make_batch(T, idx[i:i + bs], device, (st["mean"], st["std"]))
            g, _ = model.encode(b)
            out.append(g.float().cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    v = pooled_vectors(sys.argv[1], np.arange(8))
    print(v.shape)
