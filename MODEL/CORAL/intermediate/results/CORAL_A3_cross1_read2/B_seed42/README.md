# CORAL_A3_cross1_read2 on split B seed 42

Hypothesis: Adapt final cross-modal layer; read out after it

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers [1]; rna blocks last 0; prot blocks last 0; lora rna/prot/cross 0/0/False

Trainable parameters: 23100929

Val spearman 0.2814, macro per-protein spearman 0.2384, val pearson 0.3176, R2 0.0166.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A3_cross1_read2 --folder intermediate --cross 1 --n_layers 2 --hyp Adapt final cross-modal layer; read out after it


