PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
T=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common/train_adapt.py
H="Last 4 DNABERT-2 blocks plus first cross layer adapted, readout after cross layer 1"
run() {
for i in 1 2 3 4; do
$PY $T "$@" && return 0
sleep 90
done
}
for sd in 123 2026; do
run --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --seed $sd --hyp "$H"
done
run --exp CORAL_A4_rna4_only --folder deep_intermediate --rna_blocks 4 --n_layers 1 --seed 2026 --hyp "Adapt last 4 DNABERT-2 blocks only, cross layer 1 frozen, readout after cross layer 1"
