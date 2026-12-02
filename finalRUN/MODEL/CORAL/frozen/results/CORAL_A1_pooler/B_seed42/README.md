# CORAL_A1_pooler on split B seed 42

Hypothesis: Frozen CORAL pooled output (pre-classification head) with regression MLP

Extracted layers: pooler output after cross layer 2

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.1876, macro per-protein spearman 0.1696, val pearson 0.2061, R2 0.0018.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --hyp Frozen CORAL pooled output (pre-classification head) with regression MLP --layers_desc pooler output after cross layer 2


