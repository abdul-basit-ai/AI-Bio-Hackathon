import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

ROOT = "/home/ec2-user/SageMaker/finalRUN/MODEL"
OUT = os.path.join(ROOT, "PRESENTATION", "deck", "A51_results_by_model_family.pptx")

NAVY = RGBColor(0x14, 0x24, 0x3B)
INK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FAM = {
    "classical": RGBColor(0xE0, 0x6C, 0x2B),
    "deep": RGBColor(0x0F, 0x9D, 0x80),
    "found": RGBColor(0x6A, 0x4C, 0xD6),
    "transfer": RGBColor(0xC2, 0x3B, 0x7A),
    "ens": RGBColor(0x7A, 0x7A, 0x7A),
    "gnn": RGBColor(0x1F, 0x6F, 0xD1),
    "base": RGBColor(0x14, 0x4E, 0x9E),
    "intro": NAVY,
}

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def fig(p):
    return os.path.join(ROOT, p)


def add_text(slide, x, y, w, h, text, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = "Calibri"
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0
        if isinstance(it, tuple):
            lvl, it = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(6)
        r = p.add_run()
        r.text = ("• " if lvl == 0 else "– ") + it
        r.font.size = Pt(size - 2 * lvl)
        r.font.color.rgb = color if lvl == 0 else GREY
        r.font.name = "Calibri"
        p.level = lvl
    return tb


def header(slide, title, fam="intro", tag=None, subtitle=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = FAM[fam]
    bar.line.fill.background()
    add_text(slide, Inches(0.5), Inches(0.25), Inches(10.8), Inches(0.7), title, 28, True, NAVY)
    if tag:
        t = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.9), Inches(0.32), Inches(2.0), Inches(0.45))
        t.fill.solid()
        t.fill.fore_color.rgb = FAM[fam]
        t.line.fill.background()
        tf = t.text_frame
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        r = tf.paragraphs[0].add_run()
        r.text = tag
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = WHITE
    if subtitle:
        add_text(slide, Inches(0.5), Inches(0.9), Inches(12.3), Inches(0.5), subtitle, 15, False, GREY)


def footer(slide, text):
    add_text(slide, Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35), text, 10, False, GREY)


def picture(slide, path, x, y, maxw, maxh):
    with Image.open(path) as im:
        w, h = im.size
    scale = min(maxw / w, maxh / h)
    pw, ph = int(w * scale), int(h * scale)
    slide.shapes.add_picture(path, int(x + (maxw - pw) / 2), int(y + (maxh - ph) / 2), pw, ph)


def table(slide, x, y, w, rows, col_w=None, size=12, head_color=NAVY, highlight=None, row_h=0.36):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, x, y, w, Inches(row_h * nr))
    tbl = shp.table
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = int(w * cw / tot)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.text = str(val)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            f = p.runs[0].font
            f.size = Pt(size)
            f.name = "Calibri"
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = head_color
                f.bold = True
                f.color.rgb = WHITE
            elif highlight and i in highlight:
                c.fill.fore_color.rgb = RGBColor(0xDD, 0xE9, 0xFA)
                f.bold = True
                f.color.rgb = NAVY
            else:
                c.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
                f.color.rgb = INK
    return tbl


def callout(slide, x, y, w, h, text, fam="gnn", size=15):
    b = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    b.fill.solid()
    b.fill.fore_color.rgb = RGBColor(0xF5, 0xF8, 0xFD)
    b.line.color.rgb = FAM[fam]
    b.line.width = Pt(2)
    tf = b.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.15)
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.color.rgb = INK
        r.font.name = "Calibri"
        if i == 0:
            r.font.bold = True
            r.font.color.rgb = FAM[fam]


def new(title=None, fam="intro", tag=None, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    if title:
        header(s, title, fam, tag, subtitle)
    return s


def section(num, title, desc, fam):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    bg.fill.solid()
    bg.fill.fore_color.rgb = FAM[fam]
    bg.line.fill.background()
    add_text(s, Inches(0.9), Inches(2.3), Inches(11), Inches(0.8), f"Section {num}", 22, False, WHITE)
    add_text(s, Inches(0.9), Inches(2.9), Inches(11.5), Inches(1.2), title, 38, True, WHITE)
    add_text(s, Inches(0.9), Inches(4.4), Inches(11.5), Inches(1.5), desc, 18, False, WHITE)
    return s


TESTNOTE = "TEST = locked final evaluation (manifest locked before test was opened). VAL = validation. Metric: macro per-protein Spearman unless stated."

s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
add_text(s, Inches(0.9), Inches(2.0), Inches(11.5), Inches(1.4), "Predicting RNA hairpin – coat protein function (rscore)", 40, True, WHITE)
add_text(s, Inches(0.9), Inches(3.4), Inches(11.5), Inches(0.8), "Results by model family: Classical ML → Deep Learning → Foundation models → Transfer learning → Ensembles → GNN", 20, False, WHITE)
add_text(s, Inches(0.9), Inches(4.2), Inches(11.5), Inches(0.8), "with a detailed look at the best model: the locked GNN baseline sage_big_rg_scal", 20, True, RGBColor(0x9E, 0xC5, 0xFF))
add_text(s, Inches(0.9), Inches(6.2), Inches(11.5), Inches(0.5), "A51 Hackathon • PP7, MS2, Qβ • leakage-audited, locked test evaluation", 14, False, RGBColor(0xC8, 0xD2, 0xE0))

s = new("The problem and the central question", "intro")
bullets(s, Inches(0.5), Inches(1.3), Inches(6.3), Inches(5.5), [
    "Phage coat proteins (PP7, MS2, Qβ) bind RNA hairpins and repress translation",
    "Assay: hairpin placed after an mCherry start codon; bound protein blocks translation → fluorescence drops",
    "rscore = cellular repression score from a dose response (not a Kd)",
    "Task: given RNA sequence + dot-bracket structure + protein, predict rscore",
    "What matters: ranking RNAs within each protein → macro per-protein Spearman",
    "Central question: can outside information (pretrained RNA–protein models, external affinity data, folding software) improve prediction beyond assay-only models?",
], 17)
picture(s, fig("PRESENTATION/figures/fig01_problem_assay.png"), Inches(7.0), Inches(1.3), Inches(5.9), Inches(5.5))

s = new("Dataset and its challenges", "intro")
bullets(s, Inches(0.5), Inches(1.3), Inches(6.0), Inches(5.6), [
    "25,063 measurements • 9,850 unique RNAs (14–27 nt) • 3 proteins",
    "97% of rows share an RNA with another row → random row splits would leak",
    "rscore from −249 to +43; heavy negative tail (PP7 skew −4.4)",
    (1, "~6% of rows below −50 hold 77% of the squared deviation under a z-scored target"),
    "Folds are shared: 96.3% of B-test sequences have a dot-bracket seen in training",
    "Noisy replicates: agreement 0.47–0.79 depending on method (24 sequences)",
], 17)
picture(s, fig("Handoff/figures/eda_fig02_target_distribution.png"), Inches(6.7), Inches(1.3), Inches(6.3), Inches(5.5))

s = new("Leakage-controlled evaluation: five frozen protocols", "intro")
picture(s, fig("PRESENTATION/figures/fig02_dataset_splits.png"), Inches(0.4), Inches(1.15), Inches(8.2), Inches(5.8))
table(s, Inches(8.8), Inches(1.3), Inches(4.2), [
    ["Protocol", "Held out"],
    ["A", "RNA site"],
    ["B (primary)", "sequence neighbourhood (≥3 edits)"],
    ["C", "one protein"],
    ["D", "protein + neighbourhood"],
    ["E", "distance from wild type"],
], [1, 2.2], 12)
bullets(s, Inches(8.8), Inches(3.7), Inches(4.3), Inches(3.3), [
    "166 split checks, hash-pinned manifests",
    "Independent audit: PASS WITH LIMITATIONS",
    "Selection on validation only; test opened once after the lock",
    "95% paired cluster-bootstrap CIs (2,000 resamples)",
], 14)

s = new("Roadmap: every model family we tried", "intro", subtitle="Best model per family on primary protocol B. VAL = validation (optimistic, used for selection); TEST = locked held-out evaluation.")
table(s, Inches(0.5), Inches(1.5), Inches(12.3), [
    ["Family", "Models tried", "Best model", "B VAL", "B TEST"],
    ["1  Classical ML", "Ridge, Elastic net, RF, ExtraTrees, LightGBM, XGBoost, CatBoost, SVR", "ExtraTrees (rank-gauss)", "0.404", "0.376 ± 0.002"],
    ["2  Deep learning", "1D CNN, seq+structure CNN, Transformer, BiGRU, multitask", "CNN cnn_ss (rank-gauss)", "0.392–0.397", "0.315 ± 0.003 (ens 0.344)"],
    ["3  Foundation models", "CORAL (A1–A4), OmniBinder-XL (B1–B4, LoRA), M3 cross-attention", "OmniBinder frozen block 10", "0.323", "0.286 ± 0.012"],
    ["4  Transfer learning", "External MS2 affinity, ViennaRNA features", "data-only vs +affinity", "0.40–0.41", "0.366 vs 0.369 (n.s.)"],
    ["5  Ensembles", "Cross-family blends, ridge stack", "Ridge stack", "0.437", "–"],
    ["6  GNN", "GCN, SAGE, GAT, GIN, GINE, relational; pooling, conditioning, hybrids", "sage_big_rg_scal (LOCKED)", "0.458 ± 0.003", "0.397 ± 0.012 (ens 0.407)"],
    ["     GNN ensemble", "4 architectures × 3 seeds", "equal-weight mean", "0.470", "0.418 [0.378, 0.458]"],
], [1.6, 4.2, 2.3, 1.2, 2.2], 13, highlight=[6, 7], row_h=0.55)
footer(s, TESTNOTE + " ± = sd over 3 seeds; ens = mean prediction of 3 seeds.")

s = new("Overall comparison on the locked TEST partitions", "intro")
picture(s, fig("PRESENTATION/figures/fig03_model_comparison_test.png"), Inches(0.4), Inches(1.05), Inches(12.5), Inches(5.95))
footer(s, "The GNN is best on A, B and E with paired CIs; on held-out proteins (C, D) advantages over trees are mostly not established.")

section(1, "Classical machine learning", "Hand-crafted descriptors + linear models, kernels and tree ensembles", "classical")

s = new("Classical ML: features and models", "classical", "Classical ML")
bullets(s, Inches(0.5), Inches(1.3), Inches(5.6), Inches(5.6), [
    "Features (213): one-hot sequence, k-mer 1–3 frequencies, 12 structure descriptors, GC, MFE, 3 wild-type edit distances, own-WT distance, protein one-hot",
    "Targets: global z-score, per-protein z, per-protein rank-gauss (fitted on train rows only)",
    "8 learners screened on split B validation",
    "ExtraTrees = strongest classical model; reused as the reference baseline and for SHAP",
], 16)
table(s, Inches(6.4), Inches(1.3), Inches(6.5), [
    ["Model (z target, seed 42)", "B VAL macro Spearman"],
    ["ExtraTrees", "0.384"],
    ["Random forest", "0.380"],
    ["CatBoost", "0.374"],
    ["LightGBM", "0.368"],
    ["Ridge", "0.366"],
    ["SVR", "0.365"],
    ["Elastic net", "0.361"],
    ["XGBoost", "0.357"],
], [3, 2], 13, highlight=[1])
footer(s, "Source: MODEL/RESULTS/experiment_registry.csv (VAL, split B).")

s = new("Classical ML: target transform and held-out results", "classical", "Classical ML")
table(s, Inches(0.5), Inches(1.3), Inches(6.0), [
    ["Tree target (B VAL)", "LightGBM", "ExtraTrees"],
    ["per-protein z", "0.379", "0.377"],
    ["clip lowest 2%", "0.385", "0.380"],
    ["per-protein rank-gauss", "0.397", "0.404"],
], [2.4, 1, 1], 13, head_color=FAM["classical"], highlight=[3])
table(s, Inches(0.5), Inches(3.4), Inches(6.0), [
    ["TEST (3 seeds)", "A", "B", "E"],
    ["Ridge (assay-only)", "0.338", "0.343", "0.291"],
    ["ExtraTrees rank-gauss", "0.419", "0.376", "0.350"],
    ["Locked GNN (reference)", "0.441", "0.397", "0.392"],
], [2.4, 1, 1, 1], 13, head_color=FAM["classical"], highlight=[3])
bullets(s, Inches(6.9), Inches(1.3), Inches(6.0), Inches(5.5), [
    "Rank-gauss helps trees too (+0.02–0.03 VAL); tail clipping explains only part of the gain",
    "ExtraTrees is a strong, cheap baseline: within 0.02–0.04 of the GNN",
    "GNN − ExtraTrees (TEST, paired CI): A +0.029, B +0.030 [+0.004, +0.055], E +0.063 → supported",
    "Held-out protein (agnostic ExtraTrees): C 0.352, D 0.335 – on par with the agnostic GNN (C 0.361, D 0.323)",
], 16)
footer(s, TESTNOTE)

section(2, "Deep learning (from scratch)", "Sequence and sequence+structure CNNs, Transformer, BiGRU, multitask heads", "deep")

s = new("Deep learning: architectures and validation results", "deep", "Deep learning")
table(s, Inches(0.5), Inches(1.3), Inches(7.2), [
    ["Model (B VAL, 3 seeds)", "macro Spearman"],
    ["cnn_ss + protein id + rank-gauss + scalars", "0.397"],
    ["cnn_ss separate per protein, rank-gauss", "0.392 ± 0.005"],
    ["cnn_ss separate per protein, z", "0.382 ± 0.004"],
    ["cnn_ss with protein id", "0.381 ± 0.008"],
    ["cnn_ss multitask (shared encoder, per-protein heads)", "0.380 ± 0.009"],
    ["Transformer, structure + id", "0.376 ± 0.005"],
    ["cnn_ss protein-agnostic", "0.366 ± 0.003"],
    ["One-hot CNN, no structure (id)", "0.349"],
    ["BiGRU + structure", "0.338"],
], [4, 1.6], 13, head_color=FAM["deep"], highlight=[1])
bullets(s, Inches(8.0), Inches(1.3), Inches(4.9), Inches(5.6), [
    "Dot-bracket input adds ~+0.03 over sequence-only CNNs",
    "Multitask heads ≈ separate per-protein models → no measurable cross-protein transfer",
    "Protein id mostly adds a protein offset (pooled 0.368 → 0.437)",
    "Rank-gauss helps the CNN only marginally (+0.01)",
    "TEST B: CNN 0.344 (3-seed ens) vs locked GNN 0.407",
    "GNN − CNN (TEST): A +0.055, B +0.063 [+0.035, +0.090], E +0.062 → supported",
], 15)
footer(s, "Source: MODEL/DEEP_LEARNING/FINDINGS.md, MODEL/RESULTS/final_model_comparison.csv.")

section(3, "Pretrained foundation models", "CORAL (DNABERT-2 + ESM-2 + cross-modal), OmniBinder-XL, and an M3 cross-attention model", "found")

s = new("Foundation models: CORAL and OmniBinder-XL", "found", "Foundation")
table(s, Inches(0.5), Inches(1.3), Inches(7.0), [
    ["Model", "B VAL", "B TEST", "C mean", "D mean"],
    ["Omni frozen block 10, rank-gauss", "0.323", "0.286 ± 0.012", "–", "–"],
    ["Omni frozen block 10, z", "0.312", "0.272 ± 0.005", "0.265", "0.271"],
    ["CORAL A4 (last 4 RNA blocks + cross 1), rg", "0.306", "0.277 ± 0.007", "0.327", "0.252"],
    ["Locked GNN (reference)", "0.458", "0.397 ± 0.012", "0.361*", "0.323*"],
], [3.4, 0.9, 1.5, 0.9, 0.9], 12, head_color=FAM["found"], highlight=[4])
bullets(s, Inches(0.5), Inches(3.8), Inches(7.0), Inches(3), [
    "Ladders tested: final pooler → frozen intermediate blocks → adapted blocks → LoRA",
    "Adaptation gave no gain over a matched frozen control",
    "Hybrids (TEST B): GNN + CORAL −0.067 [−0.099, −0.034] (worse); GNN + Omni −0.012 (n.s.)",
], 15)
callout(s, Inches(7.9), Inches(1.3), Inches(5.0), Inches(2.6), [
    "Why so weak?",
    "Pretrained on binding/affinity, not cellular repression; pooled embeddings of 14–27 nt hairpins lose positional detail; only 3 proteins so protein-side encoders cannot be exploited.",
], "found", 14)
footer(s, "* agnostic GNN on held-out proteins (within-protein Spearman). C/D: protein-agnostic models only.")

s = new("M3 cross-attention model on frozen embeddings", "found", "Foundation")
picture(s, fig("Fatimas Approach/figures/summary_B_val.png"), Inches(0.4), Inches(1.2), Inches(7.2), Inches(5.6))
bullets(s, Inches(7.8), Inches(1.3), Inches(5.2), Inches(5.6), [
    "Omni block-8 RNA tokens + ESM-2 residues + structure embedding + bio features + bidirectional cross-attention",
    "B VAL 0.347 ± 0.010 (3 seeds), well below the GNN (0.458)",
    "Removing cross-attention (0.338) or the whole protein branch (0.343) changes nothing",
    "Unseen-protein proxy: protein branch hurts (0.271 vs 0.350 agnostic GNN)",
    "Bio features matter most (removing them: −0.03)",
], 15)
footer(s, "VAL only. Source: MODEL/Fatimas Approach/FINDINGS.md.")

section(4, "Transfer learning and external information", "External in-vitro MS2 affinity library (129,248 variants) and ViennaRNA thermodynamic features", "transfer")

s = new("External information: no reliable improvement", "transfer", "Transfer")
picture(s, fig("PRESENTATION/figures/fig08_external_information.png"), Inches(0.4), Inches(1.15), Inches(7.6), Inches(5.8))
table(s, Inches(8.2), Inches(1.3), Inches(4.7), [
    ["TEST B paired diff", "Δ [95% CI]"],
    ["+ external MS2 affinity", "+0.005 [−0.001, +0.011]"],
    ["+ ViennaRNA (VAL)", "+0.005 (n.s.)"],
    ["GNN + frozen Omni", "−0.012 [−0.031, +0.006]"],
    ["GNN + frozen CORAL", "−0.067 [−0.099, −0.034]"],
], [2.2, 2.2], 12, head_color=FAM["transfer"])
bullets(s, Inches(8.2), Inches(3.5), Inches(4.8), Inches(3.4), [
    "External library is local to wild type; 95.8% at the detection floor; 3.4% exact overlap",
    "Affinity and rscore disagree on identical sequences → assay mismatch",
    "Scope: these variants did not help; not a claim outside data is useless",
], 14)

section(5, "Ensembles", "Seed ensembles, multi-architecture ensembles and cross-family blends", "ens")

s = new("Ensembles: the most reliable small gain", "ens", "Ensembles")
table(s, Inches(0.5), Inches(1.3), Inches(7.4), [
    ["Ensemble (split B)", "VAL", "TEST"],
    ["Locked GNN single seed (mean of 3)", "0.458", "0.397 ± 0.012"],
    ["Locked GNN 3-seed mean prediction", "0.467", "0.407 [0.367, 0.448]"],
    ["4 GNN architectures × 3 seeds", "0.470", "0.418 [0.378, 0.458]"],
    ["Cross-family mean (VAL only)", "0.424", "–"],
    ["Cross-family ridge stack (VAL only)", "0.437", "–"],
], [3.4, 1, 2], 13, head_color=FAM["ens"], highlight=[3])
bullets(s, Inches(8.2), Inches(1.3), Inches(4.8), Inches(5.5), [
    "4-arch ensemble = SAGE + GAT + GINE + relational GNN, equal weights",
    "4-arch vs single seed: +0.021 [+0.011, +0.031] → supported",
    "4-arch vs 3-seed: +0.011 [+0.001, +0.021] → suggestive (q 0.051)",
    "Blending other families into the GNN did not beat GNN-only ensembles on VAL",
], 15)
footer(s, TESTNOTE)

section(6, "Graph neural networks", "RNA as a graph: nucleotides = nodes, backbone + base-pair edges from the dot-bracket", "gnn")

s = new("GNN family: what we explored", "gnn", "GNN")
table(s, Inches(0.5), Inches(1.3), Inches(6.2), [
    ["Design axis (B VAL)", "Finding"],
    ["Message passing", "GCN, SAGE, GAT, GIN, GINE, relational: all within noise"],
    ["Pooling", "mean 0.394 ≈ sum 0.392 > max / attention (overfit)"],
    ["Protein conditioning", "id after pooling best (+0.02 macro)"],
    ["Edges", "no edges 0.333 → backbone 0.384 → +base pair ~+0.02"],
    ["Target", "rank-gauss vs z: +0.045 (3/3 seeds)"],
    ["Capacity", "hidden 128, 4 blocks; wider adds little"],
    ["Row scalars", "MFE + WT distances at head help"],
], [1.6, 3.6], 12, head_color=FAM["gnn"], row_h=0.5)
table(s, Inches(7.0), Inches(1.3), Inches(5.9), [
    ["GNN variant (TEST, 3 seeds)", "A", "B", "E"],
    ["sage_big_rg_scal (LOCKED)", "0.441", "0.397", "0.392"],
    ["rel big, rank-gauss", "0.430", "0.404", "0.361"],
    ["rel big, z target", "0.410", "0.368", "0.347"],
    ["rel big rg + scalars", "–", "0.407", "–"],
    ["gat big rg + scalars", "–", "0.401", "–"],
    ["gine big rg + scalars", "–", "0.387", "–"],
    ["backbone + base pair (rel)", "0.398", "0.374", "0.336"],
    ["backbone only (rel)", "0.380", "0.362", "0.297"],
], [2.6, 0.8, 0.8, 0.8], 12, head_color=FAM["gnn"], highlight=[1], row_h=0.4)
footer(s, "Top single variants on B TEST are within seed noise of each other; the lock (chosen on B VAL before test) was not revised.")

s = new("GNN family: what made the difference", "gnn", "GNN")
callout(s, Inches(0.5), Inches(1.4), Inches(4.0), Inches(4.6), [
    "1. Assay-aware target",
    "Per-protein rank-gauss tames the heavy negative tail. Largest single gain: +0.045 VAL; TEST +0.024 on B, +0.019 on A (supported).",
], "gnn", 16)
callout(s, Inches(4.7), Inches(1.4), Inches(4.0), Inches(4.6), [
    "2. Structure as edges",
    "Local backbone context matters most (no-edge 0.333 vs 0.384). Base-pair edges add a small, configuration-dependent gain (TEST A +0.020, E +0.047, B +0.002).",
], "gnn", 16)
callout(s, Inches(8.9), Inches(1.4), Inches(4.0), Inches(4.6), [
    "3. Protein after pooling",
    "The graph vector stays protein-free; protein id + 5 row scalars join at the head. This also enables a protein-agnostic variant for unseen proteins.",
], "gnn", 16)
add_text(s, Inches(0.5), Inches(6.2), Inches(12.3), Inches(0.6), "Architecture choice (SAGE vs GAT vs relational) mattered much less than target and inputs.", 17, True, NAVY)

section(7, "The GNN baseline in detail", "Locked recipe sage_big_rg_scal – best single model, selected on split B validation", "base")

s = new("Locked recipe: sage_big_rg_scal", "base", "GNN baseline")
table(s, Inches(0.5), Inches(1.3), Inches(6.4), [
    ["Component", "Setting"],
    ["Nodes", "nucleotides: letter emb. (64) + position emb. (8)"],
    ["Edges", "backbone (i, i+1) + base pairs from dot-bracket"],
    ["Message passing", "dense GraphSAGE, 4 residual blocks, LayerNorm, GELU"],
    ["Hidden / dropout", "128 / 0.2"],
    ["Readout", "masked mean pooling → 128-d graph vector"],
    ["Head input", "graph 128 + protein emb. 16 + 5 scalars = 149"],
    ["Head", "MLP 149 → 256 → 1"],
    ["Target / loss", "per-protein rank-gauss / Huber (δ = 1)"],
    ["Optimiser", "AdamW 2e-3, wd 1e-2, OneCycle, batch 128"],
    ["Training", "≤60 epochs, patience 12 on VAL macro Spearman"],
    ["Parameters", "181,193"],
], [1.6, 3.6], 12, head_color=FAM["base"], row_h=0.42)
bullets(s, Inches(7.2), Inches(1.3), Inches(5.7), Inches(5.6), [
    "5 row scalars: MFE, edit distance to PP7 / MS2 / Qβ wild type, own-WT distance (z-scored on train rows)",
    "Predictions back-mapped to rscore scale through the protein's train quantiles",
    "Seeds 42, 123, 2026; ensemble = mean of seeds",
    "Selected on B VAL: 0.458 ± 0.003 (next: GAT 0.452, relational 0.451) – a point-estimate choice, top three within noise",
    "Small and fast: ~181k parameters vs 758k+ for M3 and billions in foundation models",
], 15)

s = new("Architecture and data flow", "base", "GNN baseline")
picture(s, fig("GNN/architecture_figures/gnn_architecture_detailed.png"), Inches(0.3), Inches(1.0), Inches(12.7), Inches(6.1))

s = new("How message passing sees the hairpin", "base", "GNN baseline")
picture(s, fig("GNN/architecture_figures/gnn_message_passing_example.png"), Inches(0.3), Inches(1.0), Inches(8.6), Inches(6.0))
bullets(s, Inches(9.1), Inches(1.3), Inches(3.9), Inches(5.6), [
    "SAGE update: z = Wₛ hᵢ + Wₙ · mean of neighbours",
    "Paired stem nodes have 3 neighbours, loop/bulge nodes 2",
    "After 4 blocks each nucleotide sees 4 hops along backbone and across pairs",
    "Dot-bracket symbols are not node features – structure enters only through edges",
    "Example: MS2 wild-type, 19 nt, 7 base pairs, one bulge, 4-nt loop",
], 14)

s = new("Per-protein rank-gauss target", "base", "GNN baseline")
picture(s, fig("GNN/architecture_figures/gnn_target_transform.png"), Inches(0.3), Inches(1.0), Inches(7.6), Inches(5.9))
bullets(s, Inches(8.1), Inches(1.2), Inches(4.9), Inches(5.7), [
    "Train quantile → inverse normal CDF, per protein, train rows only",
    "Not just scale: per-protein z gives no gain (0.398 vs 0.398); rank-gauss 0.443 (VAL)",
    "Gains concentrate at the top: AUROC for true top 10% 0.585 → 0.648",
    "TEST: A +0.019, B +0.024 supported; E +0.015 n.s.",
    "Trade-off: ranking improves, absolute error does not (E RMSE +0.37, R² −0.031)",
], 15)

s = new("Ablations: target and structure (TEST)", "base", "GNN baseline")
picture(s, fig("PRESENTATION/figures/fig06_rankgauss_ablation.png"), Inches(0.3), Inches(1.0), Inches(6.3), Inches(5.6))
picture(s, fig("PRESENTATION/figures/fig07_structural_ablation.png"), Inches(6.7), Inches(1.0), Inches(6.3), Inches(5.6))
footer(s, "Matched pairs, paired cluster-bootstrap CIs. Base-pair edges: A +0.020, B +0.002 (n.s.), E +0.047. Inference-time edge zeroing collapses the model.")

s = new("Locked GNN: results across protocols", "base", "GNN baseline")
table(s, Inches(0.5), Inches(1.3), Inches(7.6), [
    ["Split", "VAL (3 seeds)", "TEST (3 seeds)", "TEST 3-seed ens [95% CI]"],
    ["A  RNA site", "0.473 ± 0.004", "0.441 ± 0.005", "0.449 [0.411, 0.487]"],
    ["B  neighbourhood (primary)", "0.458 ± 0.003", "0.397 ± 0.012", "0.407 [0.367, 0.448]"],
    ["E  WT distance", "0.371 ± 0.005", "0.392 ± 0.014", "0.415 [0.379, 0.449]"],
    ["B  4-arch × 3-seed ensemble", "0.470", "–", "0.418 [0.378, 0.458]"],
], [2.4, 1.5, 1.5, 2.2], 13, head_color=FAM["base"], highlight=[2])
table(s, Inches(0.5), Inches(3.8), Inches(7.6), [
    ["TEST ens per protein", "PP7", "MS2", "Qβ"],
    ["A", "0.442", "0.447", "0.459"],
    ["B", "0.371", "0.453", "0.396"],
    ["E", "0.409", "0.443", "0.394"],
], [2.4, 1.2, 1.2, 1.2], 13, head_color=FAM["base"])
bullets(s, Inches(8.4), Inches(1.3), Inches(4.6), Inches(5.6), [
    "Best model on A, B and E against every other family",
    "Paired TEST gains on B: vs ExtraTrees +0.030, vs CNN +0.063, vs ridge +0.064",
    "Test below validation: B gap −0.060 [−0.100, −0.019] → selection on VAL is optimistic",
    "E rose (no buffer: 30.9% of test within 2 edits of train)",
], 15)
footer(s, TESTNOTE)

s = new("Generalisation: held-out proteins (protein-agnostic GNN)", "base", "GNN baseline")
picture(s, fig("PRESENTATION/figures/fig09_generalisation_test.png"), Inches(0.3), Inches(1.0), Inches(8.2), Inches(6.0))
table(s, Inches(8.7), Inches(1.2), Inches(4.3), [
    ["Agnostic GNN TEST", "C", "D"],
    ["PP7 held out", "0.371", "0.271"],
    ["MS2 held out", "0.325", "0.362"],
    ["Qβ held out", "0.388", "0.337"],
    ["Mean (3 seeds)", "0.361", "0.323"],
], [2, 1, 1], 12, head_color=FAM["base"], highlight=[4])
bullets(s, Inches(8.7), Inches(3.3), Inches(4.3), Inches(3.7), [
    "Same graph encoder, no protein id; 242,585 params",
    "Protein-id models are invalid on unseen proteins and were never applied there",
    "Transfer works partially, but advantage over agnostic trees mostly not established",
    "R² negative on 3/6 folds: unseen protein's scale not identifiable",
], 13)

s = new("What the GNN learned (interpretability, VAL)", "base", "GNN baseline")
picture(s, fig("PRESENTATION/figures/fig12_interpretability.png"), Inches(0.3), Inches(1.0), Inches(8.4), Inches(6.0))
bullets(s, Inches(8.9), Inches(1.2), Inches(4.1), Inches(5.8), [
    "One shared RNA scoring axis across proteins: importance profiles correlate 0.97–0.99",
    "Stability (MFE) is the strongest descriptor; more stable folds score higher",
    "Models fail on the most stable folds and on ordering the top 10% of binders",
    "Accuracy falls with distance to training: 0.53 at 3 edits → 0.39 at 6+",
    "Correlational, not causal",
], 14)

s = new("Can we beat the baseline? Follow-up GNN experiments", "base", "GNN baseline")
table(s, Inches(0.5), Inches(1.3), Inches(12.3), [
    ["Experiment", "Change vs locked baseline", "Result", "Verdict"],
    ["GNN_v3 (pre-registered)", "nucleotide roles, soft pairs, WT-structure scalars, typed edges, flanks", "B VAL −0.008 to +0.002", "null – none qualified"],
    ["GNN_templatefeat", "+11 crystal-template features (PP7 2QUX, MS2 1ZDI, Qβ 4L8H)", "B VAL 0.455 vs 0.455 (5 seeds)", "no gain"],
    ["GNN_prior (post-hoc)", "template features + agnostic form for C/D", "TEST B 0.407 vs 0.397; C 0.383 vs 0.361", "promising, not independent"],
    ["M3 cross-attention", "frozen Omni + ESM-2 + cross-attention", "B VAL 0.347", "worse"],
], [2.2, 4.4, 3.2, 2.2], 13, head_color=FAM["base"], row_h=0.6)
callout(s, Inches(0.5), Inches(4.7), Inches(12.3), Inches(1.6), [
    "Takeaway",
    "The simple locked recipe is hard to beat. Structural add-ons gave no gain; crystal-template priors may help held-out proteins, but were specified after the baseline test was seen, so they need independent confirmation.",
], "base", 15)

s = new("Limitations", "intro")
bullets(s, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.6), [
    "Validation sets shared across protocols; test sets exposed to design choices made under other protocols",
    "B does not test novel RNA folds: 96.31% of B-test sequences share an exact dot-bracket with train",
    "C is not a clean unseen-protein test (80% of C-test RNAs seen with another protein); D folds are small (~1,100 rows)",
    "Absolute scale of an unseen protein is not identifiable (negative R² on some folds)",
    "E has no buffer between partitions; only three proteins (MS2 and Qβ are homologous)",
    "Some results single-seed; 70 comparisons without multiplicity correction in the CIs",
    "No state-of-the-art claim and no comparison with published numbers (different protocol)",
], 18)

s = new("Conclusions", "intro")
callout(s, Inches(0.5), Inches(1.3), Inches(12.3), Inches(1.5), [
    "1. The GNN baseline is the best model family",
    "Locked sage_big_rg_scal: TEST B 0.397 single, 0.407 seed ensemble, 0.418 with 4 architectures – best on A, B and E with supported paired CIs over trees, CNNs and ridge.",
], "base", 16)
callout(s, Inches(0.5), Inches(3.0), Inches(12.3), Inches(1.5), [
    "2. Gains came from target handling and structure-aware inputs, not outside information",
    "Rank-gauss + graph structure helped; CORAL, OmniBinder, external MS2 affinity and ViennaRNA gave no reliable improvement.",
], "transfer", 16)
callout(s, Inches(0.5), Inches(4.7), Inches(12.3), Inches(1.5), [
    "3. What generalises is a shared, stability-linked RNA scoring axis",
    "Unseen-protein transfer is modest (0.32–0.36). Next: a new-fold split, more proteins, pretrain-then-finetune on affinity.",
], "deep", 16)
footer(s, "Reports: MODEL/RESULTS/FINAL_RESEARCH_REPORT.md • EXECUTIVE_SUMMARY.md • limitations.md")

for i, sl in enumerate(prs.slides, 1):
    if i > 1:
        add_text(sl, Inches(12.4), Inches(7.05), Inches(0.8), Inches(0.35), str(i), 10, False, GREY, PP_ALIGN.RIGHT)

prs.save(OUT)
print(OUT, len(prs.slides))
