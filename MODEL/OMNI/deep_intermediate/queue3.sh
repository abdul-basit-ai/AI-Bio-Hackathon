PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd /home/ec2-user/SageMaker/finalRUN/MODEL/OMNI
C="--extract 12 --hid_layer 8 --epochs 10 --bs 128 --warm 0 --patience 4 --lr_head 3e-4 --eval_frac 0.5"
$PY common/adapt_runner.py $C --adapt 11 12 --lr_pre 1e-6 --out deep_intermediate/screen/full2_lr1e6 --tag full2_lr1e6 > deep_intermediate/screen/full2_lr1e6.log 2>&1
$PY common/adapt_runner.py $C --adapt 9 10 11 12 --lr_pre 1e-6 --out deep_intermediate/screen/full4_lr1e6 --tag full4_lr1e6 > deep_intermediate/screen/full4_lr1e6.log 2>&1
$PY common/adapt_runner.py $C --adapt 9 10 11 12 --mode lora --rank 16 --alpha 32 --lr_pre 1e-4 --out lora/screen/lora4_r16_lr1e4 --tag lora4_r16_lr1e4 > lora/screen/lora4_r16_lr1e4.log 2>&1
