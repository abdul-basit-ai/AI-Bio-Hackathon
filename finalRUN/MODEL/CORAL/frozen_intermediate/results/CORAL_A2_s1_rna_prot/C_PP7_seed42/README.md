# CORAL_A2_s1_rna_prot on split C_PP7 seed 42

Hypothesis: Representation after first cross-modal layer

Extracted layers: after cross layer 1

Adapted layers: none (head only)

Trainable parameters: 4197377

Val spearman 0.3274, macro per-protein spearman 0.2697, val pearson 0.3142, R2 0.0429.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_rna_prot --folder frozen_intermediate --spec s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean --split C_PP7 --layers_desc after cross layer 1 --hyp Representation after first cross-modal layer


