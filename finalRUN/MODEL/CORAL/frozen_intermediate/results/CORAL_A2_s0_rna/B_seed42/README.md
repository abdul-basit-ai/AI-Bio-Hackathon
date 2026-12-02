# CORAL_A2_s0_rna on split B seed 42

Hypothesis: RNA-only pre-interaction representation

Extracted layers: DNABERT-2 output (before cross-modal), RNA mean/cls/max

Adapted layers: none (head only)

Trainable parameters: 3410945

Val spearman 0.2797, macro per-protein spearman 0.2771, val pearson 0.2931, R2 0.0509.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s0_rna --folder frozen_intermediate --spec s0_rna_mean,s0_rna_cls,s0_rna_max --layers_desc DNABERT-2 output (before cross-modal), RNA mean/cls/max --hyp RNA-only pre-interaction representation


