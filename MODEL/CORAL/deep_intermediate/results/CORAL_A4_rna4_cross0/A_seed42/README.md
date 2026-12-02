# CORAL_A4_rna4_cross0 on split A seed 42

Hypothesis: Last 4 DNABERT-2 blocks plus first cross layer adapted, readout after cross layer 1

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0]; rna blocks last 4; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 60877313

Val spearman 0.3579, macro per-protein spearman 0.3323, val pearson 0.4098, R2 0.1488.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --split A --hyp Last 4 DNABERT-2 blocks plus first cross layer adapted, readout after cross layer 1


