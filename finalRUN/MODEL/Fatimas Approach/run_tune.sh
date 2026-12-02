PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd "$(dirname "$0")"
$PY train.py --tag tune_d3 --drop 0.3
$PY train.py --tag tune_d3_lr2 --drop 0.3 --lr 2e-4
$PY train.py --tag tune_d2_wd --drop 0.2 --wd 0.1
$PY train.py --tag tune_d3_l2 --drop 0.3 --layers 2
