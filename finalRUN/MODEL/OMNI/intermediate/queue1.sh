PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd /home/ec2-user/SageMaker/finalRUN/MODEL/OMNI
for cfg in "hf_lr1e6 1e-6 0" "hf_lr5e6 5e-6 0" "hl_lr1e6 1e-6 3e-6"; do
set -- $cfg
$PY common/adapt_runner.py --extract 12 --adapt 12 --hid_layer 11 --epochs 3 --bs 128 --lr_pre $2 --lr_head $3 --eval_frac 0.5 --out intermediate/screen/$1 --tag $1 > intermediate/screen/$1.log 2>&1
done
