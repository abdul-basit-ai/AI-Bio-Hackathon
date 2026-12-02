PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
T=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common/train_adapt.py
$PY $T --exp CORAL_A4_rna4_only --folder deep_intermediate --rna_blocks 4 --n_layers 1 --hyp "Adapt last 4 DNABERT-2 blocks only, cross layer 1 frozen, readout after cross layer 1"
$PY $T --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --hyp "Last 4 DNABERT-2 blocks plus first cross layer, readout after layer 1"
