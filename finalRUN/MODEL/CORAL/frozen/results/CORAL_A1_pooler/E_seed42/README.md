# CORAL_A1_pooler on split E seed 42

Hypothesis: Frozen CORAL pooled output with regression MLP

Extracted layers: pooler output

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.1533, macro per-protein spearman 0.1324, val pearson 0.1395, R2 -0.1095.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --split E --layers_desc pooler output --hyp Frozen CORAL pooled output with regression MLP


