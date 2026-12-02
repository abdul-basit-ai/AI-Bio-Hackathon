# CORAL_A3_cross0_read1_lr1e-4 on split B seed 42

Hypothesis: Adapt first cross layer with higher pretrained LR

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [0]; rna blocks last 0; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 23100929

Val spearman 0.3029, macro per-protein spearman 0.2524, val pearson 0.2662, R2 0.0068.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A3_cross0_read1_lr1e-4 --folder intermediate --cross 0 --n_layers 1 --lr_pre 1e-4 --hyp Adapt first cross layer with higher pretrained LR


