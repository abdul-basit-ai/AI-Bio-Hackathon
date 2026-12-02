import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d=[("A1 pooler",0.170,0),("A2 s0 RNA only",0.277,0),("A2 s1 RNA only",0.291,0),("A2 s1 protein only",0.220,0),
("A2 s1 RNA+prot",0.287,0),("A2 s2 RNA+prot",0.265,0),("A2 s0+s1",0.282,0),("A3 cross 1",0.256,0),("A3 cross 2",0.238,0),
("A4 both cross",0.195,0),("A4 cross + last 2 RNA",0.279,0),("A4 + last 2 ESM-2",0.282,0),("A4 LoRA r8",0.271,0),
("A4 last 4 RNA only",0.299,0),("A4 last 8 RNA only",0.276,0),("A4 last 4 RNA + cross 1",0.299,0),
("A2 s1 rank-gauss",0.279,0),("A4 rna4_cross0 rank-gauss",0.306,0),("Hybrid pre-only",0.271,0),
("Hybrid concat",0.348,0),("Hybrid gated",0.348,0),("LightGBM (reference)",0.368,1),("Best GNN (reference, about)",0.44,1)]
d.sort(key=lambda x:x[1])
fig,ax=plt.subplots(figsize=(9,9))
cols=["#9a9a9a" if g else "#2a6fb0" for _,_,g in d]
b=ax.barh([x[0] for x in d],[x[1] for x in d],color=cols)
for r,x in zip(b,d):
    ax.text(x[1]+0.004,r.get_y()+r.get_height()/2,f"{x[1]:.3f}",va="center",fontsize=10)
ax.set_xlabel("macro Spearman (VAL)",fontsize=12)
ax.set_title("CORAL, split B, VAL (1 or 3 seeds; references seed 42)",fontsize=13)
ax.tick_params(labelsize=10)
ax.set_xlim(0,0.5)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("/home/ec2-user/SageMaker/finalRUN/MODEL/CORAL/figures/coral_macro_val.png",dpi=160,facecolor="white")
