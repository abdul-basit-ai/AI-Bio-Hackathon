# CORAL_A4_cross01_rna2_prot2 on split B seed 42

Hypothesis: Both cross layers plus last 2 RNA and last 2 ESM-2 blocks (rerun after fixing missing protein-encoder gradients)

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0, 1]; rna blocks last 2; prot blocks last 2; lora rna/prot/cross 0/0/False

Trainable parameters: 70740993

Val spearman 0.3322, macro per-protein spearman 0.2819, val pearson 0.3308, R2 0.0761.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_cross01_rna2_prot2 --folder deep_intermediate --cross 0,1 --rna_blocks 2 --prot_blocks 2 --hyp Both cross layers plus last 2 RNA and last 2 ESM-2 blocks (rerun after fixing missing protein-encoder gradients)


