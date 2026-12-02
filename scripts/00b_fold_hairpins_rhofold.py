"""Fold the hairpin library with RhoFold+ (single sequence, no MSA, GPU), saving coordinates AND
RhoFold's internal outputs (the "under the hood" features).

usage: fold_all.py MASTER.csv OUTDIR --shard I --nshards N [--recycles 1]
Per id writes  <id>.pdb  and  <id>.npz  with float16 arrays:
    single [L, C]   RhoFold single representation (row 0 of the MSA representation) after the last cycle
    pair   [L, L, C] RhoFold pair representation
    ss     [L, L]   secondary-structure logits (sigmoid -> base-pair probability)
    plddt  [L]      per-residue confidence
Resume-safe: ids with both files present are skipped. A failing sequence is logged and skipped.
Needs the RhoFold repo on PYTHONPATH and cwd = the repo (pretrained path is relative).
"""
import argparse, csv, os, sys, tempfile, time, traceback
import numpy as np
import torch
from rhofold.rhofold import RhoFold
from rhofold.config import rhofold_config
from rhofold.utils import get_device
from rhofold.utils.alphabet import get_features

ap = argparse.ArgumentParser()
ap.add_argument("master"); ap.add_argument("outdir")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--recycles", type=int, default=1, help="RhoFold default is 10; 1 is ~10x faster")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--ckpt", default="./pretrained/rhofold_pretrained_params.pt")
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

rows = [r for i, r in enumerate(csv.DictReader(open(a.master))) if i % a.nshards == a.shard][: a.limit]
model = RhoFold(rhofold_config)
model.load_state_dict(torch.load(a.ckpt, map_location="cpu")["model"])
model.eval()
dev = torch.device(get_device(a.device))
model = model.to(dev)
print(f"shard {a.shard}/{a.nshards}: {len(rows)} sequences, device {dev}, recycles {a.recycles}", flush=True)

n_ok = n_skip = n_fail = 0
t_start = time.time()
with torch.no_grad():
    for r in rows:
        pdbp = os.path.join(a.outdir, f"{r['id']}.pdb"); npzp = os.path.join(a.outdir, f"{r['id']}.npz")
        if os.path.exists(pdbp) and os.path.exists(npzp):
            n_skip += 1; continue
        try:
            with tempfile.TemporaryDirectory() as td:
                fas = os.path.join(td, "q.fasta")
                open(fas, "w").write(f">{r['id']}\n{r['seq']}\n")
                d = get_features(fas, fas)  # single sequence: the "MSA" is the sequence itself
                tok = d["tokens"].to(dev); fm = d["rna_fm_tokens"].to(dev)
                rec = None
                for _ in range(a.recycles):
                    out, rec = model.forward_one_cycle(tok, fm, rec, d["seq"])
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                plddt = out["plddt"][0].float().cpu().numpy()
                cords = out["cord_tns_pred"][-1].squeeze(0).float().cpu().numpy()
                model.structure_module.converter.export_pdb_file(d["seq"], cords, path=pdbp, chain_id=None,
                                                                 confidence=plddt, logger=None)
                tmp = npzp[:-4] + ".tmp.npz"
                np.savez_compressed(tmp,
                                    single=rec["single_fea"].squeeze(0).float().cpu().numpy().astype(np.float16),
                                    pair=rec["pair_fea"].squeeze(0).float().cpu().numpy().astype(np.float16),
                                    ss=out["ss"][0, 0].float().cpu().numpy().astype(np.float16),
                                    plddt=plddt.astype(np.float16))
                os.replace(tmp, npzp)
            n_ok += 1
        except Exception:  # noqa: BLE001 - log and keep going; the runner restarts on hard crashes
            n_fail += 1
            print(f"FAILED {r['id']} {r['seq']}\n{traceback.format_exc()}", flush=True)
            if os.path.exists(pdbp) and not os.path.exists(npzp):
                os.remove(pdbp)  # keep the "both files or none" invariant
            continue
        if n_ok % 50 == 0:
            el = time.time() - t_start
            print(f"[shard {a.shard}] ok={n_ok} skipped={n_skip} failed={n_fail} elapsed={el/60:.1f} min "
                  f"({el/n_ok:.2f} s/fold)", flush=True)
print(f"[shard {a.shard}] DONE ok={n_ok} skipped={n_skip} failed={n_fail}", flush=True)
sys.exit(1 if n_fail and n_ok == 0 and n_skip == 0 else 0)
