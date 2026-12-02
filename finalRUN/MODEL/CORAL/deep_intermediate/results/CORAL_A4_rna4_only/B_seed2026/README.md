# CORAL_A4_rna4_only on split B seed 2026

Hypothesis: Adapt last 4 DNABERT-2 blocks only, cross layer 1 frozen, readout after cross layer 1

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers []; rna blocks last 4; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 41973761

Val spearman 0.3576, macro per-protein spearman 0.3009, val pearson 0.3620, R2 0.0971.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna4_only --folder deep_intermediate --rna_blocks 4 --n_layers 1 --seed 2026 --hyp Adapt last 4 DNABERT-2 blocks only, cross layer 1 frozen, readout after cross layer 1


