# CORAL_A2_s0_rna_prot on split B seed 42

Hypothesis: Pre-interaction RNA plus protein pooled separately

Extracted layers: pre-cross RNA mean/cls/max + projected ESM-2 mean (protein identity)

Adapted layers: none (head only)

Trainable parameters: 4197377

Val spearman 0.3419, macro per-protein spearman 0.2839, val pearson 0.2904, R2 0.0276.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s0_rna_prot --folder frozen_intermediate --spec s0_rna_mean,s0_rna_cls,s0_rna_max,s0_prot_mean --layers_desc pre-cross RNA mean/cls/max + projected ESM-2 mean (protein identity) --hyp Pre-interaction RNA plus protein pooled separately


