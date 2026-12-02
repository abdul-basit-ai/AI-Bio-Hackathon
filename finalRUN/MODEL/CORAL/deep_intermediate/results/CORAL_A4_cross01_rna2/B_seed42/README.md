# CORAL_A4_cross01_rna2 on split B seed 42

Hypothesis: Both cross layers plus last 2 DNABERT-2 blocks

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0, 1]; rna blocks last 2; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 60892673

Val spearman 0.3361, macro per-protein spearman 0.2794, val pearson 0.3314, R2 0.0839.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_cross01_rna2 --folder deep_intermediate --cross 0,1 --rna_blocks 2 --hyp Both cross layers plus last 2 DNABERT-2 blocks


