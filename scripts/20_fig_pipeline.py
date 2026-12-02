"""Figure 1: the pipeline as a flowchart. usage: 20_fig_pipeline.py OUT_PNG"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import fig_style as S
S.setup()
fig, ax = plt.subplots(figsize=(13, 6.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.6); ax.axis("off"); ax.grid(False)


def box(x, y, w, h, title, body="", color=S.BLUE, fill="#ffffff", tc=S.INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=color, lw=1.6))
    ax.text(x + 0.12, y + h - 0.2, title, fontsize=9, fontweight="bold", va="top", color=tc)
    if body: ax.text(x + 0.12, y + h - 0.55, body, fontsize=7.3, va="top", color=S.INK2, linespacing=1.35)


def arrow(x1, y1, x2, y2, color=S.INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=1.4, linestyle=ls, shrinkA=0, shrinkB=0))


ax.text(0.05, 6.35, "OUTSIDE INFORMATION", fontsize=9, color=S.BLUE, fontweight="bold")
ax.text(0.05, 3.55, "THE ASSAY (9,850 hairpins, 25,062 measurements, 3 coat proteins)", fontsize=9, color=S.ORANGE, fontweight="bold")
ax.text(0.05, 1.33, "EVALUATION AND USE", fontsize=9, color=S.VIOLET, fontweight="bold")
# outside lane
box(0.05, 4.75, 2.9, 1.45, "Public PDB complexes", "1,761 entries -> 2,248 samples\ncoat-protein homologs removed\n(mmseqs2); split by protein\nclusters at 30% identity", S.BLUE)
box(3.3, 4.75, 2.9, 1.45, "Node features", "protein: C-alpha, ESM-2, orientation\nRNA: C4', base plane, pairing\nlabels: 6 A, 4.5 A, base-contact", S.BLUE)
box(6.55, 4.75, 3.2, 1.45, "STAGE 1  contact transformer", "frame averaging (4 PCA rotations),\ninvariant pair bias, cross-attention,\nno docking pose; 4.7 M parameters;\nchecked on unseen protein families", S.BLUE)
box(10.1, 4.75, 2.85, 1.45, "Crystal template", "public PDB: PP7 2QUX, MS2 1ZDI,\nQb 4L8H; which wild-type\nnucleotides touch the protein", S.BLUE)
arrow(2.95, 5.45, 3.3, 5.45); arrow(6.2, 5.45, 6.55, 5.45)
# assay lane
box(0.05, 2.0, 2.9, 1.35, "Hairpins -> 3D", "RhoFold+ single sequence, no MSA\n9,850 structures + embeddings", S.ORANGE)
box(3.3, 2.0, 2.9, 1.35, "Frozen contact model", "hairpin x protein dimer ->\ncontact maps, base readout,\nnode embeddings", S.ORANGE)
box(6.55, 2.0, 3.2, 1.35, "STAGE 2  rscore predictors", "gradient boosting and Katz CNN with\nthe outside information added;\nfine-tuning: pretrained vs scratch", S.ORANGE)
box(10.1, 2.0, 2.85, 1.35, "Data-only baselines", "wild-type distance, k-mer GBM,\nKatz CNN (one net per protein)", S.GRAY, tc=S.INK)
arrow(2.95, 2.7, 3.3, 2.7); arrow(6.2, 2.7, 6.55, 2.7); arrow(10.1, 2.7, 9.75, 2.7, S.GRAY)
arrow(8.15, 4.75, 4.75, 3.35, S.BLUE); arrow(11.5, 4.75, 8.9, 3.35, S.BLUE)
# eval lane
box(0.05, 0.1, 4.0, 1.15, "Four out-of-distribution splits", "new sequence neighbourhoods | new design classes\nnew protein | new protein AND new neighbourhoods", S.VIOLET)
box(4.4, 0.1, 4.0, 1.15, "Paired deltas with controls", "group-bootstrap 95% CI vs the data-only twin;\nshuffled-structure, no-3D, random-init controls", S.VIOLET)
box(8.75, 0.1, 4.2, 1.15, "Design (stretch)", "GNRPA search on model A, judged by\nindependent model B, vs best-of-N sampling", S.VIOLET)
arrow(8.15, 2.0, 6.4, 1.25, S.VIOLET); arrow(4.05, 0.7, 4.4, 0.7, S.VIOLET); arrow(8.4, 0.7, 8.75, 0.7, S.VIOLET)
fig.savefig(sys.argv[1], bbox_inches="tight"); print("saved", sys.argv[1])
