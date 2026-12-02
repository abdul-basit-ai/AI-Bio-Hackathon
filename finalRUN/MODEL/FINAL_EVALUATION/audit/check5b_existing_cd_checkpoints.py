import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check5"
sys.path.insert(0, str(ROOT / "MODEL" / "GNN"))
import models_gnn
rows = []
exps = ["GNN/ensemble_diversity/sage_big_rg_scal", "GNN/protein_conditioned/rel_bbbp_id_head_big_rankgauss"]
for e in exps:
    for sp in ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb", "B"]:
        for sd in [42]:
            rd = ROOT / "MODEL" / e / f"{sp}_seed{sd}"
            if not (rd / "best.pt").exists():
                continue
            cfg = yaml.safe_load(open(rd / "config.yaml"))
            sdict = torch.load(rd / "best.pt", map_location="cpu")
            W = sdict["pemb.weight"].numpy()
            norms = np.linalg.norm(W, axis=1)
            ho = sp.split("_")[1] if "_" in sp else None
            names = ["PP7", "MS2", "Qb"]
            r = {"exp": e, "split": sp, "seed": sd, "cond": cfg["model"]["cond"], "scalars": cfg["model"].get("scalars", False), "target": cfg["train"].get("target")}
            for i, nm in enumerate(names):
                r[f"emb_norm_{nm}"] = float(norms[i])
            rows.append(r)
    for sp in ["C_PP7", "C_MS2", "C_Qb", "D_PP7", "D_MS2", "D_Qb"]:
        pass
R = pd.DataFrame(rows)
R.to_csv(OUT / "existing_checkpoint_embedding_norms.csv", index=False)
print(R.to_string())
core = (ROOT / "MODEL/GNN/core.py").read_text()
mt = core[core.index("def make_target"): core.index("def rank_loss")]
out = {"id_embedding_for_heldout_protein_is_untrained": "pemb is nn.Embedding(3,16) indexed by protein id; in C_X/D_X the held-out id never occurs in train/val batches, its row receives zero gradient and keeps its random initialisation (only AdamW weight decay acts on it)",
       "rank_gauss_unseen_protein": "make_target builds stats only for proteins with train rows; the inverse leaves predictions for any other protein untransformed (identity), so the output is in gaussian units not rscore units",
       "uses_heldout_labels": False}
json.dump(out, open(OUT / "existing_cd_checkpoint_findings.json", "w"), indent=1)
