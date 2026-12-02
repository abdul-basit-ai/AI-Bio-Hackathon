PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
T=/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/common/train_adapt.py
$PY $T --exp CORAL_A4_cross01 --folder deep_intermediate --cross 0,1 --hyp "Adapt both cross-modal layers"
$PY $T --exp CORAL_A4_cross01_rna2 --folder deep_intermediate --cross 0,1 --rna_blocks 2 --hyp "Both cross layers plus last 2 DNABERT-2 blocks"
$PY $T --exp CORAL_A4_cross01_rna2_prot2 --folder deep_intermediate --cross 0,1 --rna_blocks 2 --prot_blocks 2 --hyp "Both cross layers plus last 2 RNA and last 2 ESM-2 blocks"
$PY $T --exp CORAL_A4_lora_rna4_cross --folder lora --lora_rna 4 --lora_cross --hyp "LoRA r8 on last 4 DNABERT-2 blocks and cross layers, backbone frozen"
