import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d=[("B1 first token",0.268,0),("B1 first + RNA-mean",0.261,0),("B2 block 10",0.312,0),("B2 block 22",0.306,0),
("B2 concat 4+10",0.306,0),("B2 learnable weights",0.298,0),("B2 block 10 ensemble",0.322,0),
("B3 adapt block 12",0.293,0),("B3 control lr 0",0.289,0),("B4 blocks 11-12",0.281,0),("B4 blocks 9-12",0.290,0),
("B4 LoRA r16",0.279,0),("B2 rg low reg",0.323,0),("B2 rg per-protein heads",0.318,0),("B2 rg hireg",0.313,0),
("B2 rg very strong reg",0.316,0),("B3 rg lr 1e-6",0.302,0),("B3 rg lr 0",0.308,0),
("LightGBM (reference)",0.368,1),("Best GNN (reference)",0.413,1)]
d.sort(key=lambda x:x[1])
fig,ax=plt.subplots(figsize=(9,8))
cols=["#9a9a9a" if g else "#2a6fb0" for _,_,g in d]
b=ax.barh([x[0] for x in d],[x[1] for x in d],color=cols)
for r,x in zip(b,d):
    ax.text(x[1]+0.004,r.get_y()+r.get_height()/2,f"{x[1]:.3f}",va="center",fontsize=10)
ax.set_xlabel("macro Spearman (VAL)",fontsize=12)
ax.set_title("OMNI, split B, VAL (1 to 3 seeds; references seed 42)",fontsize=13)
ax.tick_params(labelsize=10)
ax.set_xlim(0,0.47)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("/home/ec2-user/SageMaker/finalRUN/MODEL/OMNI/figures/omni_macro_val.png",dpi=160,facecolor="white")
