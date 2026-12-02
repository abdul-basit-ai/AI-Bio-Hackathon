"""Contact-model output read at the crystal-template positions: per row, the predicted contact mass of the variant at the wild-type
nucleotides that touch the protein in the public structure, relative to the wild-type hairpin's own contact mass.
usage: 13_profile_features.py DATA_DIR CF_NPZ OUT_NPZ [CH_A CH_B]   (channels of the stored profile used as 'contact' and 'secondary'; default 0 1;
4-output model: 2 3 = base-readout, backbone-readout)"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from a51ood import assay, outside
D, CF, OUT = sys.argv[1:4]
ch = [int(x) for x in sys.argv[4:6]] if len(sys.argv) > 5 else [0, 1]
df = assay.load_table(D); prof = np.load(CF)["prof"][:, ch]
RB = {r["name"]: r for r in csv.DictReader(open(f"{D}/assay/RBPs.csv"))}
F = np.zeros((len(df), len(outside.CPROF_NAMES)), np.float32)
for name, f in [("PP7", "PP7_2QUX"), ("MS2", "MS2_1ZDI"), ("Qb", "Qb_4L8H")]:
    cs, w = outside.crystal_weights(f"{D}/assay/protein_structures/{f}_dimer_hairpin.pdb")
    wt = RB[name]["wt_binding_site_rna"]; wm = outside.map_to_wt(cs, w, wt)
    col = {"PP7": "edit_dist_pp7", "MS2": "edit_dist_ms2", "Qb": "edit_dist_qb"}[name]
    wrows = np.where((df.protein.values == name) & (df[col].values == 0))[0]
    wt_prof = prof[wrows[0], :, :len(wt)]
    for i in np.where(df.protein.values == name)[0]:
        s = df.aptamer_rna.values[i]
        F[i] = outside.contact_profile_features(prof[i], len(s), outside.align_to_wt(s, wt), wm, wt_prof)
np.savez_compressed(OUT, cprof=F, names=np.array(outside.CPROF_NAMES))
print("saved", OUT, F.shape, "nan:", int(np.isnan(F).sum()))
