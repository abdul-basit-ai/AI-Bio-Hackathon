# CORAL_A2_s1_rna_only on split B seed 42

Hypothesis: RNA stream only after first cross layer (protein pooling removed)

Extracted layers: after cross layer 1 RNA only

Adapted layers: none (head only)

Trainable parameters: 3410945

Val spearman 0.2752, macro per-protein spearman 0.2908, val pearson 0.3311, R2 0.0663.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s1_rna_only --folder frozen_intermediate --spec s1_rna_mean,s1_rna_cls,s1_rna_max --layers_desc after cross layer 1 RNA only --hyp RNA stream only after first cross layer (protein pooling removed)


