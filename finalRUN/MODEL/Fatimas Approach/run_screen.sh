PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd "$(dirname "$0")"
$PY train.py --tag B_b4_esm_s42 --block 4
$PY train.py --tag B_b11_esm_s42 --block 11
$PY train.py --tag B_b8_omniprot_s42 --prot omni
$PY train.py --tag B_b8_nocross_s42 --cross 0
$PY train.py --tag B_b8_nobio_s42 --bio 0
$PY train.py --tag B_b8_nostruct_s42 --struct 0
$PY train.py --tag B_b8_noprot_pid_s42 --useprot 0 --pidemb 1
$PY train.py --tag B_b8_noprot_s42 --useprot 0
$PY train.py --tag B_b8_nobio_nostruct_s42 --bio 0 --struct 0
