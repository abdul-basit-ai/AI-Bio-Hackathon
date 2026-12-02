# CORAL_A1_pooler on split D_PP7 seed 42

Hypothesis: Frozen CORAL pooled output with regression MLP

Extracted layers: pooler output

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.1650, macro per-protein spearman 0.1491, val pearson 0.1963, R2 -0.0016.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --split D_PP7 --layers_desc pooler output --hyp Frozen CORAL pooled output with regression MLP


