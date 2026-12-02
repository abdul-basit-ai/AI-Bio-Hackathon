# CORAL_A1_pooler on split D_MS2 seed 42

Hypothesis: Frozen CORAL pooled output with regression MLP

Extracted layers: pooler output

Adapted layers: none (head only)

Trainable parameters: 1838081

Val spearman 0.1772, macro per-protein spearman 0.1848, val pearson 0.2146, R2 0.0061.

Reproduce:

    python MODEL/CORAL/common/run_frozen.py --exp CORAL_A1_pooler --folder frozen --spec pooler --split D_MS2 --layers_desc pooler output --hyp Frozen CORAL pooled output with regression MLP


