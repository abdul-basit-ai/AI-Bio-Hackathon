# CORAL_A2_s0s1_rna_prot on split B seed 123

Hypothesis: Combine pre-cross and first cross layer

Extracted layers: pre-cross and after layer 1

Adapted layers: none (head only)

Trainable parameters: 7343105

Val spearman 0.3030, macro per-protein spearman 0.2922, val pearson 0.3687, R2 0.1077.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s0s1_rna_prot --folder frozen_intermediate --spec s0_rna_mean,s0_rna_cls,s0_rna_max,s0_prot_mean,s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean --seed 123 --layers_desc pre-cross and after layer 1 --hyp Combine pre-cross and first cross layer


