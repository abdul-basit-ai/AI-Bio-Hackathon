PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
D=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common
S1=s1_rna_mean,s1_rna_cls,s1_rna_max,s1_prot_mean
run() {
for i in 1 2 3 4; do
"$@" && return 0
sleep 90
done
}
for sd in 42 123 2026; do
run $PY $D/run_frozen.py --exp CORAL_A2_s1_rna_prot_rg --folder frozen_intermediate_rg --spec $S1 --seed $sd --target rg --layers_desc "after cross layer 1" --hyp "A2 s1 RNA+protein frozen head with per-protein rank-gauss target"
done
for sd in 42 123 2026; do
run $PY $D/train_adapt.py --exp CORAL_A4_rna4_cross0_rg --folder deep_intermediate_rg --rna_blocks 4 --cross 0 --n_layers 1 --seed $sd --target rg --hyp "Last 4 DNABERT-2 blocks plus cross layer 1 with per-protein rank-gauss target"
done
