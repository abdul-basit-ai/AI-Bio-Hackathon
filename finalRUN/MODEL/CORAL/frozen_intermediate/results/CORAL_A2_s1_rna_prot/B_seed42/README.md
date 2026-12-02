# CORAL_A2_s1_rna_prot on split B seed 42

Hypothesis: Representation after first cross-modal layer

Extracted layers: after cross layer 1: RNA mean/cls/max, protein mean

Adapted layers: none (head only)

Trainable parameters: 4197377

Val spearman 0.3301, macro per-protein spearman 0.2907, val pearson 0.3271, R2 0.0522.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_rna_prot --folder frozen_intermediate --spec s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean --layers_desc after cross layer 1: RNA mean/cls/max, protein mean --hyp Representation after first cross-modal layer


