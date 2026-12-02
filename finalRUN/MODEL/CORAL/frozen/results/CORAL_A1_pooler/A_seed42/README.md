# CORAL_A1_pooler on split A seed 42

Hypothesis: Frozen CORAL pooled output with regression MLP

Extracted layers: pooler output

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.2031, macro per-protein spearman 0.2047, val pearson 0.2510, R2 0.0414.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --split A --layers_desc pooler output --hyp Frozen CORAL pooled output with regression MLP


