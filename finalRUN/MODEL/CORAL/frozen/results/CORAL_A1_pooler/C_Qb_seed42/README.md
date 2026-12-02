# CORAL_A1_pooler on split C_Qb seed 42

Hypothesis: Frozen CORAL pooled output with regression MLP

Extracted layers: pooler output

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.2444, macro per-protein spearman 0.2009, val pearson 0.1585, R2 -0.0114.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --split C_Qb --layers_desc pooler output --hyp Frozen CORAL pooled output with regression MLP


