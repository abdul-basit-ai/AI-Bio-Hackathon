# CORAL_A4_lora_rna4_cross on split B seed 42

Hypothesis: LoRA r8 on last 4 DNABERT-2 blocks and cross layers, backbone frozen

Extracted layers: RNA encoder, protein encoder, cross layers 0-1 pooled: final

Adapted layers: cross layers []; rna blocks last 0; prot blocks last 0; lora rna/prot/cross 4/0/True

Trainable parameters: 5106689

Val spearman 0.3375, macro per-protein spearman 0.2710, val pearson 0.3301, R2 0.0723.

Reproduce:

    python MODEL/CORAL/common/train_adapt.py --exp CORAL_A4_lora_rna4_cross --folder lora --lora_rna 4 --lora_cross --hyp LoRA r8 on last 4 DNABERT-2 blocks and cross layers, backbone frozen


