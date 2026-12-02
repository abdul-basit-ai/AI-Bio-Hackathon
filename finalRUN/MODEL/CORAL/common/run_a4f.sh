PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
T=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common/train_adapt.py
H="Last 4 DNABERT-2 blocks plus first cross layer adapted, readout after cross layer 1"
for sd in 123 2026; do
$PY $T --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --seed $sd --hyp "$H"
done
for sp in D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb E A; do
$PY $T --exp CORAL_A4_rna4_cross0 --folder deep_intermediate --rna_blocks 4 --cross 0 --n_layers 1 --split $sp --hyp "$H"
done
