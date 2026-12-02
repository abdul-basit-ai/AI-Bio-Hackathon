# CORAL_A3_cross0_read1 on split B seed 42

Hypothesis: Adapt first cross-modal layer; read out after it

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0]; rna blocks last 0; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 23100929

Val spearman 0.3130, macro per-protein spearman 0.2565, val pearson 0.2728, R2 0.0410.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A3_cross0_read1 --folder intermediate --cross 0 --n_layers 1 --hyp Adapt first cross-modal layer; read out after it


