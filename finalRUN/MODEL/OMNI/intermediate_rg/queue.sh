PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd /home/ec2-user/SageMaker/finalRUN/MODEL/OMNI
for cfg in "rg_ctrl_lr0 0" "rg_lr1e6 1e-6"; do
set -- $cfg
$PY common/adapt_runner.py --target rg --extract 12 --adapt 12 --hid_layer 11 --epochs 10 --bs 128 --warm 0 --patience 4 --lr_pre $2 --lr_head 3e-4 --eval_frac 0.5 --out intermediate_rg/screen/$1 --tag $1 > intermediate_rg/screen/$1.log 2>&1
done
