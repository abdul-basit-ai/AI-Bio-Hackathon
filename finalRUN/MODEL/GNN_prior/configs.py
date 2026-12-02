TRAIN = {"lr": 2e-3, "wd": 1e-2, "bs": 128, "epochs": 60, "patience": 12, "loss": "huber", "delta": 1.0, "select": "macro"}


def make_cfg(group, name, family, model, train=None, per_protein=False, hypothesis=""):
    t = dict(TRAIN)
    t.update(train or {})
    return {"group": group, "name": name, "family": family, "model": model, "train": t,
            "per_protein": per_protein, "hypothesis": hypothesis}


ALL = []


def add(*a, **k):
    ALL.append(make_cfg(*a, **k))


for arch in ["gcn", "sage", "gat", "gin", "rel", "gine"]:
    for edges, grp in [("bb", "backbone_only"), ("bbbp", "backbone_basepair")]:
        add(grp, f"{arch}_mean", "GNN", {"arch": arch, "edges": edges, "pool": "mean", "cond": "id", "cond_where": "both"},
            hypothesis=f"{arch} {edges} protein-id conditioned")

for nm, mdl in [
    ("cnn_onehot_id", {"type": "cnn", "struct": False, "cond": "id"}),
    ("cnn_plain_id", {"type": "cnn", "struct": False, "residual": False, "cond": "id"}),
    ("cnn_onehot_agnostic", {"type": "cnn", "struct": False, "cond": "none"}),
]:
    add("cnn", nm, "DEEP_LEARNING", mdl)
for nm, mdl in [
    ("cnn_ss_id", {"type": "cnn", "struct": True, "cond": "id"}),
    ("cnn_ss_agnostic", {"type": "cnn", "struct": True, "cond": "none"}),
    ("cnn_ss_idhead", {"type": "cnn", "struct": True, "cond": "idhead"}),
]:
    add("cnn_ss", nm, "DEEP_LEARNING", mdl)
for nm, mdl in [
    ("tf_seq_id", {"type": "transformer", "struct": False, "cond": "id"}),
    ("tf_ss_id", {"type": "transformer", "struct": True, "cond": "id"}),
]:
    add("transformer", nm, "DEEP_LEARNING", mdl)
add("gru", "gru_ss_id", "DEEP_LEARNING", {"type": "gru", "struct": True, "cond": "id"})
add("multitask", "cnn_ss_multihead", "DEEP_LEARNING", {"type": "cnn", "struct": True, "cond": "idhead"})
add("multitask", "cnn_ss_separate", "DEEP_LEARNING", {"type": "cnn", "struct": True, "cond": "none"}, per_protein=True)
add("multitask", "cnn_onehot_separate", "DEEP_LEARNING", {"type": "cnn", "struct": False, "cond": "none"}, per_protein=True)

for pool in ["sum", "attn", "meanmax", "max"]:
    for edges, grp in [("bb", "backbone_only"), ("bbbp", "backbone_basepair")]:
        add(grp, f"rel_{pool}", "GNN", {"arch": "rel", "edges": edges, "pool": pool, "cond": "id", "cond_where": "both"})
add("backbone_only", "rel_noedges_mean", "GNN", {"arch": "rel", "edges": "none", "pool": "mean", "cond": "id", "cond_where": "both"})
add("backbone_structfeat", "rel_bb_structfeat_mean", "GNN", {"arch": "rel", "edges": "bb", "pool": "mean", "cond": "id", "cond_where": "both", "struct_feat": True})
add("backbone_structfeat", "rel_bbbp_structfeat_mean", "GNN", {"arch": "rel", "edges": "bbbp", "pool": "mean", "cond": "id", "cond_where": "both", "struct_feat": True})

for cond in ["none", "id", "dist", "id+dist", "aa", "aa+dist", "idhead"]:
    for where in (["head", "node", "both"] if cond not in ("none", "idhead") else ["head"]):
        add("protein_conditioned", f"rel_bbbp_{cond.replace('+', '_')}_{where}", "GNN",
            {"arch": "rel", "edges": "bbbp", "pool": "mean", "cond": cond, "cond_where": where})

add("cnn_ss", "cnn_ss_dist", "DEEP_LEARNING", {"type": "cnn", "struct": True, "cond": "dist"})
add("transformer", "tf_ss_dist", "DEEP_LEARNING", {"type": "transformer", "struct": True, "cond": "dist"})

add("protein_conditioned", "rel_bb_id_head", "GNN", {"arch": "rel", "edges": "bb", "pool": "mean", "cond": "id", "cond_where": "head"})
add("protein_conditioned", "rel_bb_none_head", "GNN", {"arch": "rel", "edges": "bb", "pool": "mean", "cond": "none", "cond_where": "head"})
add("protein_conditioned", "rel_bb_dist_node", "GNN", {"arch": "rel", "edges": "bb", "pool": "mean", "cond": "dist", "cond_where": "node"})

for edges in ["bb", "bbbp"]:
    add("protein_conditioned", f"rel_{edges}_id_head_big", "GNN", {"arch": "rel", "edges": edges, "pool": "mean", "cond": "id", "cond_where": "head", "hidden": 128, "layers": 4, "dropout": 0.2, "head_hidden": 256})

VARIANTS = {
    "rankgauss": {"target": "rg"},
    "pz": {"target": "pz"},
    "rg_mse": {"target": "rg", "loss": "mse"},
    "rg_rank": {"target": "rg", "rank_weight": 1.0},
    "z_rank": {"target": "z", "rank_weight": 1.0},
}
GNN_BIG = {"arch": "rel", "edges": "bbbp", "pool": "mean", "cond": "id", "cond_where": "head", "hidden": 128, "layers": 4, "dropout": 0.2, "head_hidden": 256}
for vn, tv in VARIANTS.items():
    add("protein_conditioned", f"rel_bbbp_id_head_big_{vn}", "GNN", dict(GNN_BIG), train=tv)
    add("multitask", f"cnn_ss_separate_{vn}", "DEEP_LEARNING", {"type": "cnn", "struct": True, "cond": "none"}, per_protein=True, train=tv)

RG = {"target": "rg"}
GB = dict(GNN_BIG)
for feat, grp in [("omni_b10", "hybrid_omni"), ("coral_s1", "hybrid_coral")]:
    fd = 9216 if feat == "omni_b10" else 3072
    for mode in ["pre", "concat", "gated"]:
        add(grp, f"{feat}_{mode}", "GNN", dict(GB, hybrid=mode, feat_dim=fd), train=RG)
        ALL[-1]["feat"] = feat

add("protein_conditioned", "rel_bbbp_id_head_big_rg_scal", "GNN", dict(GB, scalars=True), train=RG)
add("protein_conditioned", "rel_bbbp_id_head_wide_rg", "GNN", dict(GB, hidden=192, layers=5, dropout=0.3), train=RG)
add("protein_conditioned", "rel_bbbp_id_head_big_rg_swa", "GNN", dict(GB), train={"target": "rg", "swa": 0.5, "epochs": 40})

PX = dict(GNN_BIG, cond="none", scalars=True)
add("protein_holdout_proxy", "agnostic_scal", "GNN", PX, train=RG)
add("protein_holdout_proxy", "aacomp_scal", "GNN", dict(PX, cond="aa", cond_where="head"), train=RG)
add("hybrid_omni_proxy", "omni_prot_concat", "GNN", dict(GB, cond="none", hybrid="concat", feat_dim=3072, use_id=False, scalars=True), train=RG)
ALL[-1]["feat"] = "omni_b10_prot"
add("hybrid_omni_proxy", "omni_pca16_concat", "GNN", dict(GB, cond="none", hybrid="concat", feat_dim=9216, use_id=False, scalars=True, pca=16), train=RG)
ALL[-1]["feat"] = "omni_b10"

GS = dict(GNN_BIG, scalars=True)
for a in ["gine", "gat", "sage"]:
    add("ensemble_diversity", f"{a}_big_rg_scal", "GNN", dict(GS, arch=a), train=RG)
add("ensemble_diversity", "cnn_ss_id_rg_scal", "DEEP_LEARNING", {"type": "cnn", "struct": True, "cond": "id", "scalars": True}, train=RG)
add("top_tail", "rel_tailw", "GNN", dict(GS), train={"target": "rg", "tail_weight": 1.0})
add("top_tail", "rel_aux", "GNN", dict(GS, aux=True), train={"target": "rg", "aux_weight": 0.5})
add("top_tail", "rel_stage2", "GNN", dict(GS), train={"target": "rg", "train_top": 0.3, "select_top": 0.3})

GP = dict(GS, arch="sage", n_extra=11)
add("gnn_prior", "sage_big_rg_scal_prior", "GNN_PRIOR", GP, train=RG,
    hypothesis="GNN_prior (v2-prior): sage_big_rg_scal (v1) plus 11 label-free crystal-template features in the row-scalar block")
