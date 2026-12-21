"""Figure 1 of the QVRP paper: QVRP pipeline, data protocol, and offline evaluation.

Run: python framework.py   (writes results/3_analysis/figures/fig_framework.png)
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

SERIF = ["TeX Gyre Termes", "Times New Roman", "Liberation Serif", "DejaVu Serif"]


def _has_font(name):
    try:
        path = font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
    except ValueError:
        return False
    return os.path.isfile(path)  # a stale font cache can list fonts whose files are gone


# Register the STIX fonts shipped with matplotlib so math text renders even with a stale font cache.
for _f in glob.glob(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "STIX*.ttf")):
    font_manager.fontManager.addfont(_f)

plt.rcParams.update({"font.family": "serif", "font.serif": SERIF})
if _has_font("STIXGeneral"):
    plt.rcParams["mathtext.fontset"] = "stix"
else:
    # Some matplotlib builds ship without STIX: set math text in the same serif font as the labels.
    _serif = next((f for f in SERIF if _has_font(f)), "DejaVu Serif")
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": _serif,
                         "mathtext.it": _serif + ":italic", "mathtext.bf": _serif + ":bold",
                         "mathtext.sf": _serif, "mathtext.cal": _serif + ":italic", "mathtext.tt": _serif,
                         "mathtext.fallback": None})

OUT = os.environ.get("FIG_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "3_analysis", "figures")
FS = 11.5          # ukuran huruf isi kotak
LINE = "#4a4a48"

STYLE = {
    "data":  dict(fc="#ffffff", ec="#6b6b6b", lw=1.3),
    "inp":   dict(fc="#eaf2fc", ec="#2a78d6", lw=1.5),
    "dep":   dict(fc="#2a78d6", ec="#1d5fae", lw=1.5),
    "probe": dict(fc="#ffffff", ec="#7a8699", lw=1.3),
    "score": dict(fc="#fdeee6", ec="#eb6834", lw=1.3),
    "main":  dict(fc="#fbd9c4", ec="#eb6834", lw=2.2),
    "hyb":   dict(fc="#e6f6ef", ec="#1baf7a", lw=2.8),
    "serve": dict(fc="#e6f6ef", ec="#1baf7a", lw=1.3),
    "esc":   dict(fc="#fde8e8", ec="#d9534f", lw=1.3),
    "off":   dict(fc="#ffffff", ec="#b5733a", lw=1.3),
}

fig, ax = plt.subplots(figsize=(15.48, 6.0))
ax.set_xlim(0, 19.35)
ax.set_ylim(0, 7.5)
ax.axis("off")
B = {}


def panel(x0, y0, x1, y1, title, fc, ec, ls="-"):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=1.2, ls=ls, zorder=0))
    ax.text(x0 + 0.15, y1 - 0.12, title, ha="left", va="top", fontsize=FS + 1, zorder=1)


def box(key, x, y, w, h, lines, kind, color="#0b0b0b", bold=True):
    s = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0", fc=s["fc"], ec=s["ec"],
                                lw=s["lw"], zorder=2))
    n = len(lines)
    for i, t in enumerate(lines):
        ax.text(x, y + (n - 1) / 2 * 0.34 - i * 0.34, t, ha="center", va="center", fontsize=FS, color=color,
                fontweight="bold" if (i == 0 and bold) else "normal", zorder=3)
    B[key] = (x, y, w, h)


def L(k): return B[k][0] - B[k][2] / 2
def R(k): return B[k][0] + B[k][2] / 2
def T(k): return B[k][1] + B[k][3] / 2
def D(k): return B[k][1] - B[k][3] / 2


def path(pts, dashed=False, arrow=True):
    """Garis siku dengan kepala panah segitiga yang digambar sendiri agar selalu lurus."""
    pts = [tuple(p) for p in pts]
    hl, hw = 0.17, 0.075
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        dx, dy = x1 - x0, y1 - y0
        n = (dx ** 2 + dy ** 2) ** 0.5
        ux, uy = dx / n, dy / n
        base = (x1 - ux * hl, y1 - uy * hl)
        pts = pts[:-1] + [base]
        tri = [(x1, y1), (base[0] - uy * hw, base[1] + ux * hw), (base[0] + uy * hw, base[1] - ux * hw)]
        ax.add_patch(Polygon(tri, closed=True, fc=LINE, ec=LINE, lw=0.6, zorder=4))
    xs, ys = zip(*pts)
    ls = (0, (4, 3)) if dashed else "-"
    ax.plot(xs, ys, color=LINE, lw=1.4, ls=ls, zorder=1, solid_capstyle="projecting", solid_joinstyle="miter")


# ---------- panel
panel(0.10, 0.10, 3.70, 7.40, r"$\bf{DATA}$ (fixed before scoring)", "#f4f4f2", "#8c8c8c")
panel(3.85, 2.55, 19.25, 7.40, r"$\bf{DEPLOYMENT}$ (no 16-bit copy, no labels, no training)", "#f2f6fb", "#9fb6d3")
panel(3.85, 0.10, 19.25, 2.35, r"$\bf{OFFLINE\ EVALUATION}$ (labels read once)", "#fbf4ee", "#c98a55", ls=(0, (5, 3)))

# ---------- DATA
box("BEN", 1.90, 6.20, 3.40, 0.95, ["Six benchmarks", "public-label splits"], "data")
box("SMP", 1.90, 4.75, 3.40, 1.25, ["Sample once", "150 items per dataset, seed 11", "900 items, same for all models"], "data")
box("TST", 1.90, 3.05, 3.40, 1.25, ["Evaluation items", "no training split,", "each item scored once"], "data")

# ---------- DEPLOYMENT
box("IN", 5.20, 4.05, 2.30, 0.95, [r"Query $x$", "question text only"], "inp")
box("REF", 8.30, 6.45, 3.10, 0.95, [r"Rank reference $F_R, F_c$", "unlabeled queries only"], "data")
box("A", 8.30, 5.10, 3.10, 0.80, ["Deployed model A", "NF4 + double quant."], "dep", color="#ffffff")
box("B", 8.30, 4.05, 3.10, 0.80, ["Probe B", "FP4 + double quant."], "probe")
box("C", 8.30, 3.00, 3.10, 0.80, ["Probe C", "NF4, no double quant."], "probe")
box("CF", 12.00, 5.10, 2.30, 0.80, ["Deployed confidence", r"$c_A$"], "score", bold=False)
box("RD", 12.00, 4.05, 2.30, 0.80, ["QVRP-Discrete", r"$R_D$"], "main")
box("RPS", 12.00, 3.00, 2.30, 0.80, [r"QVRP-Prob $R_P$", r"QVRP-Soft $R_S$"], "score", bold=False)
box("RH", 15.40, 4.55, 2.80, 1.15, [r"QVRP-Hybrid $R_H$", r"rank average of $R_D$ and $c_A$", r"fixed weight $w=0.5$"], "hyb")
box("ES", 18.30, 5.30, 1.70, 0.80, ["Escalate", r"if $R_H \geq \tau$"], "esc")
box("SV", 18.30, 3.80, 1.70, 0.80, [r"Serve $\hat{y}_A$", r"if $R_H < \tau$"], "serve")

# ---------- OFFLINE
box("F", 8.30, 1.15, 3.10, 0.80, ["16-bit model F", r"same weights, same $x$"], "off")
box("Z", 12.00, 1.15, 2.30, 0.80, ["Divergence label", r"$z(x)=1[\hat{y}_A \neq \hat{y}_F]$"], "off")
box("EV", 17.10, 1.15, 3.50, 1.10, ["Evaluation, once", "after all scores are fixed", "AUROC, AUPRC, risk-coverage"], "off")

# ---------- edges: data
path([(B["BEN"][0], D("BEN")), (B["SMP"][0], T("SMP"))])
path([(B["SMP"][0], D("SMP")), (B["TST"][0], T("TST"))])
path([(R("TST"), B["TST"][1] + 0.25), (5.20, B["TST"][1] + 0.25), (5.20, D("IN"))])
path([(B["TST"][0], D("TST")), (B["TST"][0], B["F"][1]), (L("F"), B["F"][1])], dashed=True)

# query to variants and to the rank reference
bx = 6.45
path([(R("IN"), B["IN"][1]), (bx, B["IN"][1])], arrow=False)
path([(bx, B["C"][1]), (bx, B["REF"][1])], arrow=False)
for k in ("A", "B", "C", "REF"):
    path([(bx, B[k][1]), (L(k), B[k][1])])

# variants to scores (bus)
bus = 10.30
for k in ("A", "B", "C"):
    path([(R(k), B[k][1] - (0.18 if k == "A" else 0)), (bus, B[k][1] - (0.18 if k == "A" else 0))], arrow=False)
path([(bus, B["C"][1]), (bus, B["A"][1] - 0.18)], arrow=False)
path([(bus, B["RD"][1]), (L("RD"), B["RD"][1])])
path([(R("A"), B["A"][1] + 0.18), (L("CF"), B["A"][1] + 0.18)])
path([(bus, B["C"][1]), (bus, 2.75), (L("RPS"), 2.75)])

# scores to hybrid
hx = 13.55
path([(R("CF"), B["CF"][1]), (hx, B["CF"][1]), (hx, B["RH"][1] + 0.35), (L("RH"), B["RH"][1] + 0.35)])
path([(R("RD"), B["RD"][1]), (hx, B["RD"][1]), (hx, B["RH"][1] - 0.35), (L("RH"), B["RH"][1] - 0.35)])
path([(R("REF"), B["REF"][1]), (15.40, B["REF"][1]), (15.40, T("RH"))])

# decision
dx = 17.10
path([(R("RH"), B["RH"][1]), (dx, B["RH"][1])], arrow=False)
path([(dx, B["SV"][1]), (dx, B["ES"][1])], arrow=False)
path([(dx, B["ES"][1]), (L("ES"), B["ES"][1])])
path([(dx, B["SV"][1]), (L("SV"), B["SV"][1])])

# offline
path([(R("F"), B["F"][1]), (L("Z"), B["F"][1])], dashed=True)
path([(R("Z"), B["Z"][1]), (L("EV"), B["Z"][1])], dashed=True)
path([(15.40, D("RH")), (15.40, T("EV"))], dashed=True)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig_framework.png"), dpi=600, bbox_inches="tight", pad_inches=0.03)
