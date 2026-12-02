# CORAL_A2_s1_prot_only on split B seed 42

Hypothesis: RNA-conditioned protein stream only

Extracted layers: after cross layer 1 protein only

Adapted layers: none (head only)

Trainable parameters: 3410945

Val spearman 0.2790, macro per-protein spearman 0.2205, val pearson 0.2242, R2 -0.0008.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_prot_only --folder frozen_intermediate --spec s1_prot_mean,s1_prot_cls,s1_prot_max --layers_desc after cross layer 1 protein only --hyp RNA-conditioned protein stream only


