PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd "$(dirname "$0")"
for s in 123 2026; do
$PY train.py --tag B_b8_esm_s$s --seed $s
$PY train.py --tag B_b11_esm_s$s --block 11 --seed $s
$PY train.py --tag B_b4_esm_s$s --block 4 --seed $s
$PY train.py --tag B_b8_omniprot_s$s --prot omni --seed $s
$PY train.py --tag B_b8_nocross_s$s --cross 0 --seed $s
$PY train.py --tag B_b8_nobio_s$s --bio 0 --seed $s
$PY train.py --tag B_b8_nostruct_s$s --struct 0 --seed $s
$PY train.py --tag B_b8_noprot_s$s --useprot 0 --seed $s
$PY train.py --tag B_b8_noprot_pid_s$s --useprot 0 --pidemb 1 --seed $s
done
$PY train.py --tag B_b8_nobio_nostruct_s123 --bio 0 --struct 0 --seed 123
$PY train.py --tag B_b8_nobio_nostruct_s2026 --bio 0 --struct 0 --seed 2026
