PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd "$(dirname "$0")"
$PY train.py --tag tune_lr1e3 --lr 1e-3
$PY train.py --tag tune_d0 --drop 0.0
$PY train.py --tag tune_bs32_lr2e4 --bs 32 --lr 2e-4 --drop 0.1
