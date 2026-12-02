PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
T=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common/train_adapt.py
$PY $T --exp CORAL_A4_rna8_only --folder deep_intermediate --rna_blocks 8 --n_layers 1 --hyp "Adapt last 8 DNABERT-2 blocks only, readout after frozen cross layer 1"
$PY $T --exp CORAL_A4_rna4_only --folder deep_intermediate --rna_blocks 4 --n_layers 1 --seed 123 --hyp "Adapt last 4 DNABERT-2 blocks only, cross layer 1 frozen, readout after cross layer 1"
$PY $T --exp CORAL_A4_rna4_only --folder deep_intermediate --rna_blocks 4 --n_layers 1 --seed 2026 --hyp "Adapt last 4 DNABERT-2 blocks only, cross layer 1 frozen, readout after cross layer 1"
