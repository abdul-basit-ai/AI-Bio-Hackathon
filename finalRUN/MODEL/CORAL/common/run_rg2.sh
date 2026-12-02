PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
D=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common
run() {
for i in 1 2 3 4; do
"$@" && return 0
sleep 90
done
}
for sp in D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb E A; do
run $PY $D/train_adapt.py --exp CORAL_A4_rna4_cross0_rg --folder deep_intermediate_rg --rna_blocks 4 --cross 0 --n_layers 1 --split $sp --target rg --hyp "Last 4 DNABERT-2 blocks plus cross layer 1 with per-protein rank-gauss target"
done
