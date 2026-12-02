# CORAL_A4_cross01 on split B seed 42

Hypothesis: Adapt both cross-modal layers

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0, 1]; rna blocks last 0; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 42004481

Val spearman 0.2872, macro per-protein spearman 0.1947, val pearson 0.2760, R2 -0.0208.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_cross01 --folder deep_intermediate --cross 0,1 --hyp Adapt both cross-modal layers


