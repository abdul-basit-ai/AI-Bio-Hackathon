# CORAL_A1_pooler on split C_PP7 seed 42

Hypothesis: Frozen CORAL pooled output with regression MLP

Extracted layers: pooler output

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.1754, macro per-protein spearman 0.1673, val pearson 0.2098, R2 0.0018.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --split C_PP7 --layers_desc pooler output --hyp Frozen CORAL pooled output with regression MLP


