export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /home/ec2-user/SageMaker/finalRUN/MODEL/FINAL_EVALUATION/code
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python run_gnn_family.py --model all 2>&1 | grep -E "val_macro|Error|Traceback"
/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python run_omni.py 2>&1 | grep -E "val_macro|Error|Traceback"
