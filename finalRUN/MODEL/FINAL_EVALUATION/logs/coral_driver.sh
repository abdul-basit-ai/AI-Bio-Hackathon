export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /home/ec2-user/SageMaker/finalRUN/MODEL/FINAL_EVALUATION/code
for sd in 42 123 2026; do /home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python run_coral.py --split B --seed $sd 2>&1 | tail -1; done
for s in A E C_PP7 C_MS2 C_Qb D_PP7 D_MS2 D_Qb; do /home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python run_coral.py --split $s --seed 42 2>&1 | tail -1; done
