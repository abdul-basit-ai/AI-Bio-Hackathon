import os
import copy
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/ec2-user/SageMaker/finalRUN/MODEL"
FIG = os.path.join(HERE, "figures")
PPTX_OUT = os.path.join(HERE, "TensorBOUND_A51_results.pptx")
PDF_OUT = os.path.join(HERE, "TensorBOUND_A51_results.pdf")
PREVIEW = os.path.join(HERE, "preview")
os.makedirs(PREVIEW, exist_ok=True)

for f in ("/usr/share/fonts/urw-base35/NimbusSans-Regular.otf", "/usr/share/fonts/urw-base35/NimbusSans-Bold.otf"):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
PDF_FONT = ["Nimbus Sans", "DejaVu Sans"]
PPT_FONT = "Arial"

W, H = 13.333, 7.5
NAVY = "#0E2A47"
INK = "#191919"
INK2 = "#5F6B7A"
LINE = "#E3E8EF"
SOFT = "#F4F7FB"
BLUE = "#257de0"
FAM = {"intro": NAVY, "classical": "#f47230", "deep": "#00b894", "found": "#6a4ce2", "gnn": "#257de0",
       "prior": "#1757ac", "v3": "#0e3d7e"}


def T(x, y, w, h, text, size=16, bold=False, color=INK, align="left", valign="top", anim=None):
    return dict(kind="text", x=x, y=y, w=w, h=h, text=text, size=size, bold=bold, color=color, align=align, valign=valign, anim=anim)


def R(x, y, w, h, fill, line=None, rounded=False, anim=None):
    return dict(kind="rect", x=x, y=y, w=w, h=h, fill=fill, line=line, rounded=rounded, anim=anim)


def I(path, x, y, w, h, anim=None):
    return dict(kind="image", path=path, x=x, y=y, w=w, h=h, anim=anim)


def TB(x, y, w, rows, colw, rowh, size=12, head=NAVY, hl=(), anim=None):
    return dict(kind="table", x=x, y=y, w=w, rows=rows, colw=colw, rowh=rowh, size=size, head=head, hl=hl, anim=anim)


def tile(x, y, w, h, value, label, color, anim=None, vsize=34):
    return [R(x, y, w, h, SOFT, rounded=True, anim=anim), R(x, y + 0.18, 0.07, h - 0.36, color, anim=anim),
            T(x + 0.25, y + 0.12, w - 0.35, 0.75, value, vsize, True, color, anim=anim),
            T(x + 0.25, y + 0.12 + vsize / 72 * 1.25, w - 0.35, h - 0.17 - vsize / 72 * 1.25, label, 13, False, INK2, anim=anim)]


def header(title, fam, kicker):
    return [R(0, 0, W, 0.09, FAM[fam]),
            T(0.6, 0.32, 9.5, 0.35, kicker.upper(), 12, True, FAM[fam]),
            T(0.6, 0.6, 12.1, 0.75, title, 28, True, NAVY)]


def footer(n, note=None):
    out = [R(0.6, 7.05, W - 1.2, 0.01, LINE), T(0.6, 7.1, 4, 0.3, "TensorBOUND · A51 Hackathon", 10, False, INK2),
           T(W - 1.6, 7.1, 1.0, 0.3, str(n), 10, False, INK2, "right")]
    if note:
        out.append(T(4.2, 7.1, 7.4, 0.3, note, 10, False, INK2, "center"))
    return out


def img_fit(path, x, y, w, h):
    with Image.open(path) as im:
        iw, ih = im.size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    return x + (w - pw) / 2, y + (h - ph) / 2, pw, ph


slides = []

s = [R(0, 0, W, H, NAVY), R(0, 0, 0.18, H, BLUE),
     T(0.9, 1.15, 11, 0.4, "A51 HACKATHON  ·  RNA–PROTEIN FUNCTION PREDICTION", 14, True, "#8FB8EE"),
     T(0.9, 1.75, 11.5, 1.3, "TensorBOUND", 66, True, "#FFFFFF"),
     T(0.9, 3.05, 11.5, 0.9, "Predicting how strongly an RNA hairpin works with a phage coat protein (PP7, MS2, Qβ)", 22, False, "#D5E2F2")]
for i, (v, l) in enumerate([("25,063", "measurements · 9,850 RNAs · 3 proteins"), ("5", "leakage-controlled split protocols"),
                            ("0.418", "best held-out score (GNN ensemble, split B test)")]):
    x = 0.9 + i * 3.95
    s += [R(x, 4.65, 3.6, 1.55, "#16385C", rounded=True, anim=1), R(x, 4.83, 0.07, 1.19, BLUE, anim=1),
          T(x + 0.28, 4.77, 3.2, 0.7, v, 36, True, "#FFFFFF", anim=1), T(x + 0.28, 5.42, 3.2, 0.7, l, 13.5, False, "#B9CBE0", anim=1)]
slides.append(s)

s = header("A fair test: what the model never sees", "intro", "Data split")
s += [I(os.path.join(FIG, "split_schematic.png"), 0.5, 1.45, 8.9, 4.15, anim=1),
      I(os.path.join(FIG, "split_distance.png"), 0.5, 5.6, 8.9, 1.4, anim=2)]
pts = [("166", "automated split checks"), ("≥ 3 edits", "between train and test RNAs (B, D)"),
       ("1 ×", "test opened once, after the model was locked"), ("PASS", "independent leakage audit")]
for i, (v, l) in enumerate(pts):
    s += tile(9.8, 1.55 + i * 1.33, 3.0, 1.18, v, l, BLUE, anim=3, vsize=24)
s += footer(2, "B = primary protocol")
slides.append(s)

s = header("Architectural solutions we built", "intro", "Approaches")
rows = [["Family", "Models", "RNA representation", "Protein input", "B test"],
        ["Classical ML", "Ridge, elastic net, RF, ExtraTrees, LightGBM, XGBoost, CatBoost, SVR", "one-hot, k-mers, structure descriptors, MFE", "one-hot", "0.377"],
        ["Deep learning", "CNN, sequence + structure CNN, Transformer, BiGRU, multitask", "sequence + dot-bracket tokens", "id / per-protein heads", "0.344"],
        ["Pretrained models", "CORAL, OmniBinder-XL, M3 cross-attention", "frozen / adapted language-model embeddings", "ESM-2 / Omni tokens", "0.297"],
        ["External information", "MS2 affinity library, ViennaRNA features", "descriptors + external scores", "one-hot", "0.381"],
        ["GNN baseline", "GraphSAGE on the nucleotide graph", "nodes = nucleotides; backbone + base-pair edges", "embedding after pooling", "0.407"],
        ["GNN_prior", "baseline + 11 crystal-template features", "same graph", "+ template features", "0.423*"],
        ["GNN_v3", "5 single-change structural variants", "roles, soft pairs, typed edges, flanks", "same", "no gain (val)"]]
s += [TB(0.6, 1.55, 12.13, rows, [1.7, 3.6, 3.3, 1.9, 1.2], 0.6, 13, NAVY, hl=(5, 6, 7), anim=1)]
s += footer(3, "Macro per-protein Spearman, held-out test, mean of 3 seeds · * post-hoc")
slides.append(s)

s = header("Classical ML: strong, cheap baselines", "classical", "Category 1 · Classical ML")
s += [I(os.path.join(FIG, "classical.png"), 0.5, 1.5, 8.2, 5.4)]
s += tile(9.2, 1.7, 3.6, 1.6, "0.377", "ExtraTrees on held-out test (B)", FAM["classical"], anim=1)
s += tile(9.2, 3.5, 3.6, 1.6, "+0.02", "from a per-protein rank-gauss target", FAM["classical"], anim=2)
s += tile(9.2, 5.3, 3.6, 1.6, "213", "hand-crafted sequence & structure features", FAM["classical"], anim=3)
s += footer(4, "Validation, split B")
slides.append(s)

s = header("Deep learning: structure helps, but plateaus", "deep", "Category 2 · Deep learning")
s += [I(os.path.join(FIG, "deep.png"), 0.5, 1.5, 8.2, 5.4)]
s += tile(9.2, 1.7, 3.6, 1.6, "0.344", "best CNN on held-out test (B)", FAM["deep"], anim=1)
s += tile(9.2, 3.5, 3.6, 1.6, "+0.03", "from adding dot-bracket structure", FAM["deep"], anim=2)
s += tile(9.2, 5.3, 3.6, 1.6, "≈ 0", "gain from multitask heads", FAM["deep"], anim=3)
s += footer(5, "Validation, split B")
slides.append(s)

s = header("Pretrained models & outside data did not help", "found", "Category 3 · Pretrained & external")
s += [I(os.path.join(FIG, "outside.png"), 0.5, 1.45, 12.3, 4.3)]
s += tile(0.6, 5.65, 3.8, 1.25, "0.297", "best pretrained model on test (B)", FAM["found"], anim=1, vsize=28)
s += tile(4.75, 5.65, 3.8, 1.25, "−0.067", "adding CORAL features to the GNN", FAM["found"], anim=2, vsize=28)
s += tile(8.9, 5.65, 3.85, 1.25, "+0.005", "external MS2 affinity (not significant)", "#d1477f", anim=3, vsize=28)
s += footer(6)
slides.append(s)

s = header("GNN baseline: the RNA as a graph", "gnn", "Category 4 · GNN baseline (best model)")
s += [I(os.path.join(ROOT, "GNN/architecture_figures/gnn_architecture_detailed.png"), 0.45, 1.45, 9.1, 5.55, anim=1)]
s += tile(9.85, 1.6, 2.95, 1.25, "0.458", "validation (B, 3 seeds)", FAM["gnn"], anim=2, vsize=28)
s += tile(9.85, 3.0, 2.95, 1.25, "0.407", "held-out test (B, 3-seed mean)", FAM["gnn"], anim=2, vsize=28)
s += tile(9.85, 4.4, 2.95, 1.25, "181k", "parameters, trains in minutes", FAM["gnn"], anim=2, vsize=28)
s += [T(9.85, 5.85, 2.95, 1.1, "Nucleotides = nodes · backbone + base-pair edges · protein joins after pooling · rank-gauss target", 12, False, INK2, anim=3)]
s += footer(7)
slides.append(s)

s = header("GNN_prior: adding crystal-structure knowledge", "prior", "GNN version 2 · GNN_prior")
s += [I(os.path.join(FIG, "gnn_prior.png"), 0.5, 1.45, 7.9, 5.5)]
s += [T(8.9, 1.6, 3.9, 1.3, "+11 label-free features from protein–RNA crystal complexes (PP7 2QUX, MS2 1ZDI, Qβ 4L8H)", 14, False, INK, anim=1)]
s += tile(8.9, 3.05, 3.9, 1.35, "+0.039", "on unseen protein Qβ (C)", FAM["prior"], anim=2, vsize=30)
s += tile(8.9, 4.55, 3.9, 1.35, "0.423", "split B test (vs 0.407 baseline)", FAM["prior"], anim=2, vsize=30)
s += [T(8.9, 6.1, 3.9, 0.8, "Post-hoc: designed after the baseline test was seen, so it needs independent confirmation", 12, False, INK2, anim=3)]
s += footer(8, "Shaded rows: held-out protein")
slides.append(s)

s = header("GNN_v3: structural add-ons are already captured", "v3", "GNN version 3 · GNN_v3")
s += [I(os.path.join(FIG, "gnn_v3.png"), 0.5, 1.6, 8.0, 4.9)]
s += tile(8.95, 1.7, 3.85, 1.4, "5", "pre-registered single changes, 3 seeds each", FAM["v3"], anim=1, vsize=30)
s += tile(8.95, 3.3, 3.85, 1.4, "> +0.005", "required gain, positive in 2 of 3 seeds", FAM["v3"], anim=1, vsize=30)
s += tile(8.95, 4.9, 3.85, 1.4, "0 / 5", "qualified, so the baseline stays", FAM["v3"], anim=2, vsize=30)
s += footer(9, "Validation, split B; test never used")
slides.append(s)

s = header("Why GNNs win, version by version", "gnn", "Results")
s += [I(os.path.join(FIG, "final.png"), 0.4, 1.45, 12.5, 5.0, anim=1)]
s += [R(0.6, 6.45, 12.13, 0.5, SOFT, rounded=True, anim=2),
      T(0.8, 6.47, 11.8, 0.45, "The graph view of the RNA plus an assay-aware target beats every other family; ensembles and crystal priors add a little more.", 14, True, NAVY, "center", "middle", anim=2)]
s += footer(10)
slides.append(s)

s = [R(0, 0, W, H, NAVY), R(0, 0, 0.18, H, BLUE),
     T(0.9, 0.9, 11, 0.4, "TAKEAWAYS", 14, True, "#8FB8EE"),
     T(0.9, 1.35, 11.5, 1.0, "Structure-aware graphs win", 44, True, "#FFFFFF")]
for i, (v, l) in enumerate([("01", "A GNN on the nucleotide graph is the best model on every RNA-split protocol (A, B, E)"),
                            ("02", "The gains came from structure and an assay-aware target, not from pretrained models or outside data"),
                            ("03", "Crystal-template priors (GNN_prior) are a promising lead for proteins the model has never seen")]):
    y = 2.75 + i * 1.15
    s += [T(0.9, y, 1.0, 0.8, v, 30, True, BLUE, anim=i + 1), T(2.0, y + 0.08, 10.4, 0.9, l, 19, False, "#E3ECF7", anim=i + 1)]
s += [T(0.9, 6.35, 11, 0.6, "Thank you  ·  TensorBOUND", 20, True, "#8FB8EE")]
slides.append(s)


def rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def add_animations(slide, groups):
    if not groups:
        return
    ids = iter(range(3, 10000))
    seq_children = []
    for order in sorted(groups):
        spids = groups[order]
        effects = []
        for k, spid in enumerate(spids):
            node = "clickEffect" if k == 0 else "withEffect"
            effects.append(f'''<p:par><p:cTn id="{next(ids)}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" nodeType="{node}"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:set><p:cBhvr><p:cTn id="{next(ids)}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set><p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{next(ids)}" dur="500"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect></p:childTnLst></p:cTn></p:par>''')
        seq_children.append(f'''<p:par><p:cTn id="{next(ids)}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst><p:par><p:cTn id="{next(ids)}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{"".join(effects)}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>''')
    xml = f'''<p:timing xmlns:p="{P}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>{"".join(seq_children)}</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'''
    slide._element.append(etree.fromstring(xml))


def add_transition(slide):
    xml = f'<p:transition xmlns:p="{P}" spd="med"><p:fade/></p:transition>'
    slide._element.append(etree.fromstring(xml))


def build_pptx():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for spec in slides:
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        groups = {}
        for e in spec:
            k = e["kind"]
            if k == "rect":
                shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if e["rounded"] else MSO_SHAPE.RECTANGLE,
                                          Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                if e["rounded"]:
                    shp.adjustments[0] = min(0.12, 0.12 / max(e["h"], 0.1))
                shp.fill.solid()
                shp.fill.fore_color.rgb = rgb(e["fill"])
                if e["line"]:
                    shp.line.color.rgb = rgb(e["line"])
                else:
                    shp.line.fill.background()
                shp.shadow.inherit = False
            elif k == "text":
                shp = sl.shapes.add_textbox(Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                tf = shp.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE}[e["valign"]]
                p = tf.paragraphs[0]
                p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[e["align"]]
                r = p.add_run()
                r.text = e["text"]
                r.font.size = Pt(e["size"])
                r.font.bold = e["bold"]
                r.font.name = PPT_FONT
                r.font.color.rgb = rgb(e["color"])
            elif k == "image":
                x, y, w, h = img_fit(e["path"], e["x"], e["y"], e["w"], e["h"])
                shp = sl.shapes.add_picture(e["path"], Inches(x), Inches(y), Inches(w), Inches(h))
            elif k == "table":
                rows = e["rows"]
                nr, nc = len(rows), len(rows[0])
                gf = sl.shapes.add_table(nr, nc, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["rowh"] * nr))
                shp = gf
                tbl = gf.table
                tot = sum(e["colw"])
                for j, cw in enumerate(e["colw"]):
                    tbl.columns[j].width = Inches(e["w"] * cw / tot)
                for i, row in enumerate(rows):
                    tbl.rows[i].height = Inches(e["rowh"])
                    for j, val in enumerate(row):
                        c = tbl.cell(i, j)
                        c.text = val
                        c.margin_left = c.margin_right = Inches(0.1)
                        c.vertical_anchor = MSO_ANCHOR.MIDDLE
                        para = c.text_frame.paragraphs[0]
                        para.alignment = PP_ALIGN.CENTER if j == nc - 1 else PP_ALIGN.LEFT
                        f = para.runs[0].font
                        f.size = Pt(e["size"] if i else e["size"] + 0.5)
                        f.name = PPT_FONT
                        f.bold = i == 0 or j == 0 or (i in e["hl"] and j == nc - 1)
                        c.fill.solid()
                        if i == 0:
                            c.fill.fore_color.rgb = rgb(e["head"])
                            f.color.rgb = rgb("#FFFFFF")
                        elif i in e["hl"]:
                            c.fill.fore_color.rgb = rgb("#E4EEFB")
                            f.color.rgb = rgb(NAVY)
                        else:
                            c.fill.fore_color.rgb = rgb("#FFFFFF" if i % 2 else SOFT)
                            f.color.rgb = rgb(INK)
                tblPr = tbl._tbl.tblPr
                for a in ("bandRow", "firstRow"):
                    tblPr.set(a, "0")
            if e.get("anim"):
                groups.setdefault(e["anim"], []).append(shp.shape_id)
        add_transition(sl)
        add_animations(sl, groups)
    prs.save(PPTX_OUT)


T2P = TextToPath()


def text_width(s, size, bold):
    fp = FontProperties(family=PDF_FONT, weight="bold" if bold else "normal", size=size)
    w, _, _ = T2P.get_text_width_height_descent(s, fp, ismath=False)
    return w / 72.0


def wrap(s, size, bold, width):
    lines = []
    for para in s.split("\n"):
        cur = ""
        for word in para.split(" "):
            t = word if not cur else cur + " " + word
            if text_width(t, size, bold) <= width or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def draw_text(ax, x, y, w, h, s, size, bold, color, align, valign):
    lines = wrap(s, size, bold, w)
    lh = size * 1.2 / 72
    total = lh * len(lines)
    y0 = y if valign == "top" else y + (h - total) / 2
    xx = {"left": x, "center": x + w / 2, "right": x + w}[align]
    for i, ln in enumerate(lines):
        ax.text(xx, y0 + i * lh + size * 0.93 / 72, ln, fontsize=size, fontweight="bold" if bold else "normal",
                color=color, ha=align, va="baseline", family=PDF_FONT)
    return total


def render_pdf():
    overflow = []
    with PdfPages(PDF_OUT) as pdf:
        for n, spec in enumerate(slides, 1):
            fig = plt.figure(figsize=(W, H))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)
            ax.axis("off")
            ax.add_patch(Rectangle((0, 0), W, H, color="white", zorder=-10))
            for e in spec:
                k = e["kind"]
                if k == "rect":
                    if e["rounded"]:
                        r = min(0.12, e["h"] / 2)
                        ax.add_patch(FancyBboxPatch((e["x"], e["y"]), e["w"], e["h"], boxstyle=f"round,pad=0,rounding_size={r}",
                                                    fc=e["fill"], ec=e["line"] or "none", lw=1))
                    else:
                        ax.add_patch(Rectangle((e["x"], e["y"]), e["w"], e["h"], fc=e["fill"], ec=e["line"] or "none", lw=0))
                elif k == "text":
                    hgt = draw_text(ax, e["x"], e["y"], e["w"], e["h"], e["text"], e["size"], e["bold"], e["color"], e["align"], e["valign"])
                    if hgt > e["h"] + 0.05:
                        overflow.append((n, e["text"][:40], round(hgt, 2), e["h"]))
                elif k == "image":
                    x, y, w, h = img_fit(e["path"], e["x"], e["y"], e["w"], e["h"])
                    ax.imshow(plt.imread(e["path"]), extent=(x, x + w, y + h, y), zorder=1, interpolation="lanczos")
                elif k == "table":
                    rows = e["rows"]
                    tot = sum(e["colw"])
                    cws = [e["w"] * c / tot for c in e["colw"]]
                    nc = len(rows[0])
                    for i, row in enumerate(rows):
                        yy = e["y"] + i * e["rowh"]
                        fill = e["head"] if i == 0 else ("#E4EEFB" if i in e["hl"] else ("#FFFFFF" if i % 2 else SOFT))
                        ax.add_patch(Rectangle((e["x"], yy), e["w"], e["rowh"], fc=fill, ec="none", zorder=2))
                        ax.plot([e["x"], e["x"] + e["w"]], [yy + e["rowh"]] * 2, color=LINE, lw=0.8, zorder=3)
                        xx = e["x"]
                        for j, val in enumerate(row):
                            bold = i == 0 or j == 0 or (i in e["hl"] and j == nc - 1)
                            col = "#FFFFFF" if i == 0 else (NAVY if i in e["hl"] else INK)
                            sz = e["size"] if i else e["size"] + 0.5
                            hgt = draw_text(ax, xx + 0.1, yy, cws[j] - 0.2, e["rowh"], val, sz, bold, col,
                                            "center" if j == nc - 1 else "left", "middle")
                            if hgt > e["rowh"]:
                                overflow.append((n, "table:" + val[:30], round(hgt, 2), e["rowh"]))
                            xx += cws[j]
            for t in ax.texts:
                t.set_zorder(5)
            pdf.savefig(fig)
            fig.savefig(os.path.join(PREVIEW, f"slide_{n:02d}.png"), dpi=80)
            plt.close(fig)
    return overflow


if __name__ == "__main__":
    build_pptx()
    ov = render_pdf()
    print(PPTX_OUT)
    print(PDF_OUT)
    print("slides", len(slides))
    for o in ov:
        print("OVERFLOW", o)
