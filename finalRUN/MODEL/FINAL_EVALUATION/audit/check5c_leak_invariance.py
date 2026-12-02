import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "check5"
sys.path.insert(0, str(ROOT / "MODEL" / "GNN" / "protein_agnostic_cd"))
import agnostic_cd
from agnostic_cd import core, D, CFGS

torch.backends.cudnn.deterministic = True
dev = torch.device("cuda")
out = {}
for name in ["agnostic_rg_unseen_pooled", "agnostic_rg_global"]:
    cfg = {**CFGS[name], "train": {**CFGS[name]["train"], "epochs": 4}}
    for split, held in [("C_PP7", "PP7"), ("D_Qb", "Qb")]:
        d, T = core.get_tensors()
        tr, va = D.train_val(split)
        tr, va = torch.from_numpy(tr), torch.from_numpy(va)
        y0 = T["y"].clone()
        res = []
        for variant in ["original_labels", "heldout_protein_labels_scrambled", "original_labels_rerun"]:
            T["y"] = y0.clone()
            if variant != "original_labels":
                m = torch.from_numpy((d.rbp.to_numpy() == held))
                g = torch.Generator().manual_seed(1)
                T["y"][m] = torch.randn(int(m.sum()), generator=g) * 500
            log = []
            model, info = core.fit_one(cfg, tr, va, 42, dev, T, log)
            ds = (info["dist_mean"], info["dist_std"])
            p = info["inv"](core.predict(model, T, va, dev, ds), T["prot"][va].numpy())
            res.append(p)
        T["y"] = y0
        has_pemb = any(k.startswith("pemb") for k in model.state_dict())
        out[f"{name}/{split}"] = {"max_abs_diff_val_predictions": float(np.max(np.abs(res[0] - res[1]))), "identical": bool(np.array_equal(res[0], res[1])), "max_abs_diff_rerun_same_labels_noise_floor": float(np.max(np.abs(res[0] - res[2]))),
                                  "model_has_protein_embedding": has_pemb, "n_val": len(va), "n_heldout_rows_in_train_or_val": int((d.rbp.to_numpy()[np.concatenate([tr.numpy(), va.numpy()])] == held).sum())}
        print(name, split, out[f"{name}/{split}"], flush=True)
json.dump(out, open(OUT / "heldout_label_invariance.json", "w"), indent=1)
