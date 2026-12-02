PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd /home/ec2-user/SageMaker/finalRUN/MODEL/OMNI
F="$PY common/finalize_frozen.py --layers b10 --parts first prot rna --seeds 42 123 2026"
$F --folder frozen_rg/base --exp_id OMNI_RG_B2_b10_base --cfg '{"target":"rg","p_in":0.1,"p_h":0.1,"wd":0.01}' --hyp "B2 block 10 all3, per-protein rank-gauss target, low reg"
$F --folder frozen_rg/hireg --exp_id OMNI_RG_B2_b10_hireg --cfg '{"target":"rg","p_in":0.5,"p_h":0.5,"wd":0.1}' --hyp "B2 block 10 all3, rank-gauss, strong dropout and wd"
$F --folder frozen_rg/vhireg --exp_id OMNI_RG_B2_b10_vhireg --cfg '{"target":"rg","p_in":0.6,"p_h":0.5,"wd":0.3}' --hyp "B2 block 10 all3, rank-gauss, very strong dropout and wd"
$F --folder frozen_rg/phead --exp_id OMNI_RG_B2_b10_phead --cfg '{"target":"rg","p_in":0.1,"p_h":0.1,"wd":0.01,"phead":true}' --hyp "B2 block 10 all3, rank-gauss, per-protein output heads"
$F --folder frozen_rg/phead_hireg --exp_id OMNI_RG_B2_b10_phead_hireg --cfg '{"target":"rg","p_in":0.5,"p_h":0.5,"wd":0.1,"phead":true}' --hyp "B2 block 10 all3, rank-gauss, per-protein heads, strong reg"
