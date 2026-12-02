# CORAL_A2_s1_rna_prot_rg on split B seed 123

Hypothesis: A2 s1 RNA+protein frozen head with per-protein rank-gauss target

Extracted layers: after cross layer 1

Adapted layers: none (head only)

Trainable parameters: 4197377

Val spearman 0.3486, macro per-protein spearman 0.2827, val pearson 0.2539, R2 -0.0185.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_rna_prot_rg --folder frozen_intermediate_rg --spec s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean --seed 123 --target rg --layers_desc after cross layer 1 --hyp A2 s1 RNA+protein frozen head with per-protein rank-gauss target


