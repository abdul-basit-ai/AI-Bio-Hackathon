cd /home/ec2-user/SageMaker/finalRUN/MODEL/TRANSFER_LEARNING
PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
export OMP_NUM_THREADS=2
for s in 7 123; do
for cfg in "B0_baseline_s$s|" "V1_vienna_s$s|vienna" "X1_ext_affinity_s$s|ext"; do
e=${cfg%%|*}; f=${cfg##*|}
$PY run.py --exp $e --split B --feats "$f" --seed $s 2>&1 | grep -E "macro|ok"
done; done
