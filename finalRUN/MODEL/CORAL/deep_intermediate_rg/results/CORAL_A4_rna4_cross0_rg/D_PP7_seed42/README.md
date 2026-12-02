# CORAL_A4_rna4_cross0_rg on split D_PP7 seed 42

Hypothesis: Last 4 DNABERT-2 blocks plus cross layer 1 with per-protein rank-gauss target

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0]; rna blocks last 4; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 60877313

Val spearman 0.3714, macro per-protein spearman 0.2838, val pearson 0.3421, R2 0.0565.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna4_cross0_rg --folder deep_intermediate_rg --rna_blocks 4 --cross 0 --n_layers 1 --split D_PP7 --target rg --hyp Last 4 DNABERT-2 blocks plus cross layer 1 with per-protein rank-gauss target


