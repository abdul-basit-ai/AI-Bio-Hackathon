# CORAL_A2_s2_rna_prot on split B seed 42

Hypothesis: Representation after final cross-modal layer

Extracted layers: after cross layer 2: RNA mean/cls/max, protein mean

Adapted layers: none (head only)

Trainable parameters: 4197377

Val spearman 0.3122, macro per-protein spearman 0.2654, val pearson 0.3078, R2 0.0468.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A2_s2_rna_prot --folder frozen_intermediate --spec s2_rna_mean,s2_rna_cls,s2_rna_max,s2_prot_mean --layers_desc after cross layer 2: RNA mean/cls/max, protein mean --hyp Representation after final cross-modal layer


