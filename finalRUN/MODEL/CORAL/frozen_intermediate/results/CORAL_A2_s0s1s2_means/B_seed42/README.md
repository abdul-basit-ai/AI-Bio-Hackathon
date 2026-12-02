# CORAL_A2_s0s1s2_means on split B seed 42

Hypothesis: Multi-stage fusion

Extracted layers: mean-pooled RNA and protein at all three stages

Adapted layers: none (head only)

Trainable parameters: 5770241

Val spearman 0.3332, macro per-protein spearman 0.2674, val pearson 0.2922, R2 0.0179.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s0s1s2_means --folder frozen_intermediate --spec s0_rna_mean,s1_rna_mean,s2_rna_mean,s0_prot_mean,s1_prot_mean,s2_prot_mean --layers_desc mean-pooled RNA and protein at all three stages --hyp Multi-stage fusion


