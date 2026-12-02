PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd "$(dirname "$0")"
for sp in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do
$PY train.py --tag ${sp}_b11_esm_s42 --split $sp --block 11
done
for s in 42 123 2026; do
for h in PP7 MS2 Qb; do
$PY train.py --tag Bproxy_${h}_b11_esm_s$s --held $h --block 11 --seed $s
$PY train.py --tag Bproxy_${h}_b11_noprot_s$s --held $h --block 11 --useprot 0 --seed $s
$PY train.py --tag Bproxy_${h}_b11_omniprot_s$s --held $h --block 11 --prot omni --seed $s
done
done
