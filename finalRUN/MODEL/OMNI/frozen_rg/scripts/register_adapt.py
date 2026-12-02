import shutil
import sys

sys.path.insert(0, "/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/common")
from register import *

O = Path("/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI")
runs = [
    ("intermediate/screen/cold_lr1e6", "intermediate/results/B_seed42", "OMNI_B3_blk12_lr1e6", 42, "B3 adapt block 12 fully (lr 1e-6), extract block 12, cold head", "hid cache 11"),
    ("intermediate/screen/cold_lr1e6_seed123", "intermediate/results/B_seed123", "OMNI_B3_blk12_lr1e6", 123, "B3 adapt block 12 fully (lr 1e-6), extract block 12, cold head", "hid cache 11"),
    ("intermediate/screen/cold_ctrl_lr0", "intermediate/results_control/B_seed42", "OMNI_B3_control_blk12_lr0", 42, "Control: identical pipeline with pretrained lr 0 (block frozen)", "hid cache 11"),
    ("intermediate/screen/cold_ctrl_lr0_seed123", "intermediate/results_control/B_seed123", "OMNI_B3_control_blk12_lr0", 123, "Control: identical pipeline with pretrained lr 0 (block frozen)", "hid cache 11"),
    ("intermediate/screen/e12_a12_lr1e5", "intermediate/results_nocache/lr1e5_B_seed42", "OMNI_B3_nocache_lr1e5", 42, "B3 no-cache full recompute, warm-started head, block lr 1e-5, head lr 1e-4... see log", "full recompute, no cache"),
    ("intermediate/screen/e12_a12_lr2e6", "intermediate/results_nocache/lr2e6_B_seed42", "OMNI_B3_nocache_lr2e6", 42, "B3 no-cache full recompute, warm-started head, block lr 2e-6", "full recompute, no cache"),
    ("intermediate/screen/e12_a12_lr5e7", "intermediate/results_nocache/lr5e7_B_seed42", "OMNI_B3_nocache_lr5e7", 42, "B3 no-cache full recompute, warm-started head, block lr 5e-7", "full recompute, no cache"),
    ("intermediate/screen/ctrl_headonly", "intermediate/results_nocache/headonly_B_seed42", "OMNI_B3_nocache_headonly_ctrl", 42, "Control: warm head fine-tuned, block lr 0", "full recompute, no cache"),
    ("deep_intermediate/screen/full2_lr1e6", "deep_intermediate/full2/results/B_seed42", "OMNI_B4_full2_blk11-12", 42, "B4 adapt blocks 11-12 fully, lr 1e-6", "hid cache 8"),
    ("deep_intermediate/screen/full4_lr1e6", "deep_intermediate/full4/results/B_seed42", "OMNI_B4_full4_blk9-12", 42, "B4 adapt blocks 9-12 fully, lr 1e-6", "hid cache 8"),
    ("lora/screen/lora4_r16_lr1e4", "lora/results/B_seed42", "OMNI_B4_lora4_r16_blk9-12", 42, "B4 LoRA r16 on blocks 9-12, lr 1e-4", "hid cache 8"),
]
for src, dst, eid, seed, hyp, note in runs:
    s, d_ = O / src, O / dst
    if not (s / "metrics.json").exists():
        continue
    if d_.exists():
        shutil.rmtree(d_)
    shutil.copytree(s, d_)
    r = json.loads((d_ / "metrics.json").read_text())
    cfg = f"extract={r['extract_block']} adapted={r['adapted_blocks']} mode={r['mode']} lr_pre={r['args']['lr_pre']} lr_head={r['args']['lr_head']} bs={r['args']['bs']}"
    notes = f"{note}; trainable_pretrained={r['trainable_pretrained_params']}; weights_changed={r['weights_changed_tensors']}/{r['n_trainable_tensors']}; best_epoch={r['best_epoch']}"
    a = register_dir(d_, eid, "omnibinder-XL adapted + MLP", hyp, "B", seed, cfg, notes=notes, rel=f"OMNI/{eid}/B_seed{seed}")
    print(eid, seed, a["ok"], round(r["val"]["overall"]["spearman"], 4), r["val"]["macro_spearman"])
