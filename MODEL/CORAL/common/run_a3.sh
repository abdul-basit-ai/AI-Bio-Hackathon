PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
T=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common/train_adapt.py
$PY $T --exp CORAL_A3_cross0_read1 --folder intermediate --cross 0 --n_layers 1 --hyp "Adapt first cross-modal layer; read out after it" 
$PY $T --exp CORAL_A3_cross1_read2 --folder intermediate --cross 1 --n_layers 2 --hyp "Adapt final cross-modal layer; read out after it"
$PY $T --exp CORAL_A3_cross0_read1_lr1e-4 --folder intermediate --cross 0 --n_layers 1 --lr_pre 1e-4 --hyp "Adapt first cross layer with higher pretrained LR"
