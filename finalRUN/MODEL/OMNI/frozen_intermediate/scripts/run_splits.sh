PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd /home/ec2-user/SageMaker/finalRUN/MODEL/OMNI
LOW='{"p_in":0.1,"p_h":0.1,"wd":0.01}'
$PY common/finalize_frozen.py --folder frozen_intermediate/b10_all3 --exp_id OMNI_B2_b10_first-prot-rna --layers b10 --parts first prot rna --cfg "$LOW" --splits A D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb E --hyp "B2 frozen block-10 output, first+protein-mean+RNA-mean pooling"
$PY common/finalize_frozen.py --folder frozen/fin_first --exp_id OMNI_B1_fin_first --layers fin --parts first --cfg "$LOW" --splits A D_PP7 D_MS2 D_Qb C_PP7 C_MS2 C_Qb E --hyp "B1 frozen original pre-head first-token representation + MLP"
