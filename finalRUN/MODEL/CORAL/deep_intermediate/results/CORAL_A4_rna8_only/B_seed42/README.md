# CORAL_A4_rna8_only on split B seed 42

Hypothesis: Adapt last 8 DNABERT-2 blocks only, readout after frozen cross layer 1

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers []; rna blocks last 8; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 79750145

Val spearman 0.3288, macro per-protein spearman 0.2758, val pearson 0.3292, R2 0.0679.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna8_only --folder deep_intermediate --rna_blocks 8 --n_layers 1 --hyp Adapt last 8 DNABERT-2 blocks only, readout after frozen cross layer 1


