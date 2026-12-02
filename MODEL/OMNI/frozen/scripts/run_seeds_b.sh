PY=/home/ec2-user/SageMaker/cml_work/work/venv_coral/bin/python
cd /home/ec2-user/SageMaker/finalRUN/MODEL/OMNI
F="$PY common/finalize_frozen.py"
LOW='{"p_in":0.1,"p_h":0.1,"wd":0.01}'
HI='{"p_in":0.5,"p_h":0.5,"wd":0.1}'
$F --folder frozen_intermediate/wsum_spread --exp_id OMNI_B2_wsum_spread --layers b4 b8 b12 b16 b20 --parts first prot rna --cfg '{"wsum":true}' --hyp "B2 learnable softmax-weighted combination of blocks 4,8,12,16,20"
$F --folder frozen_intermediate/b10_all3 --exp_id OMNI_B2_b10_first-prot-rna --layers b10 --parts first prot rna --cfg "$LOW" --seeds 123 2026 --hyp "B2 frozen block-10 output, first+protein-mean+RNA-mean pooling"
$F --folder frozen_intermediate/b22_all3 --exp_id OMNI_B2_b22_first-prot-rna --layers b22 --parts first prot rna --seeds 123 2026 --hyp "B2 frozen block-22 output, first+protein-mean+RNA-mean pooling"
$F --folder frozen_intermediate/concat_b4_b10 --exp_id OMNI_B2_concat_b4_b10 --layers b4 b10 --parts first prot rna --seeds 123 2026 --hyp "B2 concat blocks 4 and 10 pooled features"
$F --folder frozen/fin_first --exp_id OMNI_B1_fin_first --layers fin --parts first --cfg "$LOW" --seeds 123 2026 --hyp "B1 frozen original pre-head first-token representation + MLP"
$F --folder frozen/fin_first-rna --exp_id OMNI_B1_fin_first-rna --layers fin --parts first rna --cfg "$HI" --seeds 123 2026 --hyp "B1 frozen final ln_f first-token plus RNA-pooled + MLP"
