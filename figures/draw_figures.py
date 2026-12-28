"""Figures of the article. All figures are drawn at the text width of a two-column IEEEtran page, 516 pt.
The typeface is Inter if it is installed or if Inter-*.otf or Inter-*.ttf lie beside this file, otherwise Helvetica Neue, Arial, or DejaVu Sans.
usage: python figures/draw_figures.py [number ...]      reads <results>/figure_data.json, writes <results>/figures/fig*.pdf
"""

import sys, os, glob, json, numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, PathPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from exif.config import RES

OUT = RES + "figures"
os.makedirs(OUT, exist_ok=True)
WID = 516 / 72.27


def truetype():
    """OpenType Inter with PostScript outlines is turned into TrueType first, since PDF files of matplotlib embed only TrueType outlines correctly"""
    import tempfile
    from fontTools import subset
    from fontTools.ttLib import TTFont, newTable
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    old = [e for e in fm.fontManager.ttflist if e.name == "Inter" and e.fname.lower().endswith(".otf")]
    src = {os.path.basename(p): p for p in [e.fname for e in old] + glob.glob(HERE + "/Inter-*.otf")}
    tmp = tempfile.mkdtemp()
    chars = [
        c
        for a, b in (
            (0x20, 0x17F),
            (0x370, 0x3FF),
            (0x2010, 0x2044),
            (0x2070, 0x209F),
            (0x2100, 0x214F),
            (0x2190, 0x22FF),
        )
        for c in range(a, b + 1)
    ]
    for n in ("Regular", "Italic", "Medium", "SemiBold", "Bold"):
        if f"Inter-{n}.otf" not in src:
            continue
        t = TTFont(src[f"Inter-{n}.otf"])
        s = subset.Subsetter(subset.Options(name_IDs=["*"], layout_features=[], notdef_outline=True))
        s.populate(unicodes=chars)
        s.subset(t)
        gs = t.getGlyphSet()
        G = {}
        for g in t.getGlyphOrder():
            pen = TTGlyphPen(None)
            gs[g].draw(Cu2QuPen(pen, t["head"].unitsPerEm / 2000, reverse_direction=True))
            G[g] = pen.glyph()
        t["loca"] = newTable("loca")
        t["glyf"] = y = newTable("glyf")
        y.glyphOrder = t.getGlyphOrder()
        y.glyphs = G
        del t["CFF "]
        if "VORG" in t:
            del t["VORG"]
        for g in G:
            y[g].recalcBounds(y)
            t["hmtx"][g] = (t["hmtx"][g][0], getattr(y[g], "xMin", 0))
        m = t["maxp"]
        m.tableVersion = 0x00010000
        [
            setattr(m, k, v)
            for k, v in dict(
                maxZones=1,
                maxTwilightPoints=0,
                maxStorage=0,
                maxFunctionDefs=0,
                maxInstructionDefs=0,
                maxStackElements=0,
                maxSizeOfInstructions=0,
                maxComponentElements=0,
                maxPoints=0,
                maxContours=0,
                maxCompositePoints=0,
                maxCompositeContours=0,
                maxComponentDepth=0,
            ).items()
        ]
        t["post"].formatType = 2.0
        t["post"].extraNames = []
        t["post"].mapping = {}
        t["post"].glyphOrder = t.getGlyphOrder()
        t.sfntVersion = "\000\001\000\000"
        t.save(f"{tmp}/Inter-{n}.ttf")
    if os.listdir(tmp):
        fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist if e not in old]
        [fm.fontManager.addfont(f"{tmp}/{p}") for p in sorted(os.listdir(tmp))]
    [fm.fontManager.addfont(p) for p in glob.glob(HERE + "/Inter-*.ttf")]


INK, SUB, HAIR, PAPER = "#1C2430", "#59636F", "#D9DDE2", "#FBFAF6"
NAVY, BRICK, OCHRE, FOREST, STEEL, PLUM, TEAL = (
    "#24446E",
    "#A5383F",
    "#C9912F",
    "#43765F",
    "#6089B0",
    "#72528A",
    "#2F8C88",
)
OPC = dict(
    MA="#34659A",
    EMA="#7FA8CC",
    MED="#2F8C88",
    QUANT="#C9912F",
    LIN="#A5383F",
    HOLD="#D98666",
    CLIP="#72528A",
    GAP="#74934A",
)
OPN = dict(
    MA="Moving average",
    EMA="Exponential avg.",
    MED="Median",
    QUANT="Rounding",
    LIN="Linear interp.",
    HOLD="Hold",
    CLIP="Clipping",
    GAP="Gap filling",
)
OPS_ = dict(MA="MA", EMA="EMA", MED="Med", QUANT="Rnd", LIN="Lin", HOLD="Hold", CLIP="Clip", GAP="Gap")
SEQ = LSC.from_list("seq", ["#FCFAF4", "#F6EAD2", "#EFD3A8", "#E6B48A", "#D98F78"])
BLU = LSC.from_list("blu", ["#FAFBFB", "#E3EBF1", "#C3D4E3", "#9DB9D2", "#7A9FC2"])
BASE, SMALL, HEAD = 8.6, 8.0, 9.6


def setup():
    truetype()
    have = {e.name for e in fm.fontManager.ttflist}
    face = next(n for n in ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans") if n in have)
    mpl.rcParams.update(
        {
            "font.family": face,
            "font.size": BASE,
            "axes.labelsize": BASE,
            "xtick.labelsize": SMALL,
            "ytick.labelsize": SMALL,
            "legend.fontsize": SMALL,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.major.pad": 1.8,
            "ytick.major.pad": 1.8,
            "axes.labelpad": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": face,
            "mathtext.it": face + ":italic",
            "mathtext.bf": face + ":bold",
            "axes.unicode_minus": True,
            "hatch.linewidth": 0.55,
        }
    )


def light(c, a):
    c = np.array(to_rgb(c))
    return tuple(1 - (1 - c) * a)


def dark(c, a):
    return tuple(np.array(to_rgb(c)) * a)


def lum(c):
    c = np.array(to_rgb(c))
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(c @ [0.2126, 0.7152, 0.0722])


def ink(c, bg="#F7F5F1", r=4.7):
    """the darkest shade needed for text of colour c to reach contrast r on the background"""
    for a in np.arange(1, 0.2, -0.02):
        if (lum(bg) + 0.05) / (lum(dark(c, a)) + 0.05) >= r:
            return dark(c, a)
    return INK


class Sheet:
    """a figure whose panels are placed in inches from the lower left corner"""

    def __init__(s, h):
        s.h = h
        s.fig = plt.figure(figsize=(WID, h))

    def ax(s, x, y, w, h, **k):
        return s.fig.add_axes([x / WID, y / s.h, w / WID, h / s.h], **k)

    def head(s, x, y, letter, title):
        s.fig.text(x / WID, y / s.h, f"({letter})", fontsize=HEAD, fontweight="bold", va="baseline")
        s.fig.text((x + 0.23) / WID, y / s.h, title, fontsize=HEAD, fontweight="semibold", va="baseline")

    def save(s, name):
        s.fig.savefig(f"{OUT}/{name}.pdf")
        print(name)
        return s.fig


def gbar(ax, x0, y0, w, h, c, a0=0.34, z=3):
    """horizontal bar that runs from a tint to the full colour"""
    if w == 0:
        return
    g = np.linspace(0, 1, 128)[None, :, None]
    ax.imshow(
        1 - (1 - np.array(to_rgb(c))) * (a0 + (1 - a0) * g),
        extent=(x0, x0 + w, y0, y0 + h),
        aspect="auto",
        origin="lower",
        zorder=z,
        interpolation="bilinear",
    )


def glow(ax, x, y, c, lw=1.5, z=4, w=3.2, **k):
    for i in range(3, 0, -1):
        ax.plot(x, y, color=c, lw=lw + w * i / 3, alpha=0.05, zorder=z - 0.1, solid_capstyle="round")
    return ax.plot(x, y, color=c, lw=lw, zorder=z, **k)[0]


def under(ax, x, y, y0, c, z=1, a=0.25):
    x, y = np.asarray(x, float), np.asarray(y, float)
    p = Polygon(np.r_[np.c_[x, y], [[x[-1], y0], [x[0], y0]]], closed=True, fc="none", ec="none")
    ax.add_patch(p)
    im = np.ones((64, 1, 4))
    im[..., :3] = to_rgb(c)
    im[..., 3] = np.linspace(0, a, 64)[:, None]
    ax.imshow(
        im, extent=(x.min(), x.max(), y0, max(y.max(), y0 + 1e-9)), aspect="auto", origin="lower", zorder=z
    ).set_clip_path(p)


def bare(ax):
    ax.tick_params(length=0, pad=1.8)
    [s.set_visible(False) for s in ax.spines.values()]


def tile(ax, x, y, c, w=1.0, h=1.0):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="white", lw=0.9))


# ================================================================ Fig. 1, method
def fig1(D):
    H = 2.70
    S = Sheet(H)
    ax = S.ax(0, 0, WID, H)
    ax.set_xlim(0, WID)
    ax.set_ylim(0, H)
    ax.axis("off")
    T = 8.0
    R_ = "round,pad=0,rounding_size=%.3f"

    def card(x, y, w, h, c, fill=0.055, r=0.05, z=2):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle=R_ % r, fc=light(c, fill), ec=light(c, 0.42), lw=0.6, zorder=z)
        )

    def txt(x, y, s, c=INK, sz=T, ha="center", va="center", w="medium", z=9, **k):
        return ax.text(x, y, s, fontsize=sz, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)

    def zone(x, y, w, h, c, title, align="left"):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle=R_ % 0.07, fc=light(c, 0.045), ec=light(c, 0.30), lw=0.55, zorder=0.5)
        )
        if title:
            txt(x + 0.065 if align == "left" else x + w / 2, y + h - 0.04, title, ink(c), 8.8, align, "top", "semibold")

    def tip(p, d, c, s=0.05, z=6):
        d = np.array(d, float)
        n = np.array([-d[1], d[0]])
        p = np.array(p)
        ax.add_patch(
            Polygon(
                [p, p - d * s * 1.35 + n * s * 0.62, p - d * s, p - d * s * 1.35 - n * s * 0.62],
                closed=True,
                fc=c,
                ec="none",
                zorder=z,
            )
        )

    def path(v, cd, c, lw, z, ls="-", a=1.0, halo=1.3):
        ax.add_patch(
            PathPatch(Path(v, cd), fc="none", ec="white", lw=lw + halo, alpha=0.92, zorder=z - 0.01, capstyle="butt")
        )
        ax.add_patch(
            PathPatch(
                Path(v, cd),
                fc="none",
                ec=c,
                lw=lw,
                alpha=a,
                zorder=z,
                linestyle=ls,
                capstyle="round" if ls == "-" else "butt",
            )
        )

    def wire(p, q, c, lw=1.0, a=0.9, bend=0.5, z=1.5, arrow=False, vert=True, ls="-"):
        (x0, y0), (x1, y1) = p, q
        m = (y0 + (y1 - y0) * bend) if vert else (x0 + (x1 - x0) * bend)
        path(
            [(x0, y0), (x0, m), (x1, m), (x1, y1)] if vert else [(x0, y0), (m, y0), (m, y1), (x1, y1)],
            [1, 4, 4, 4],
            c,
            lw,
            z,
            ls,
            a,
        )
        if arrow:
            tip(q, (0, np.sign(y1 - y0)) if vert else (np.sign(x1 - x0), 0), c, z=z + 0.2)

    def chip(x, y, op, r=0.082, z=8):
        c = OPC[op]
        ax.add_patch(Circle((x, y), r, fc="white", ec=c, lw=1.4, zorder=z))
        s = r * 0.58
        g = dict(color=ink(c, r=3.4), lw=1.2, zorder=z + 0.1, solid_capstyle="round", solid_joinstyle="round")
        u = np.linspace(-1, 1, 40)
        if op == "CLIP":
            ax.plot(x + s * u, y + s * np.minimum(1.25 * np.cos(u * 2.6) - 0.1, 0.45), **g)
        if op == "LIN":
            ax.plot(
                x + s * np.array([-1, -0.2, 0.35, 1]),
                y + s * np.array([-0.7, 0.6, -0.25, 0.75]),
                marker="o",
                ms=1.8,
                **g,
            )
        if op == "QUANT":
            ax.step(x + s * np.linspace(-1, 1, 5), y + s * np.array([-0.8, -0.35, 0.1, 0.5, 0.85]), where="mid", **g)
        if op == "HOLD":
            ax.step(x + s * np.linspace(-1, 1, 4), y + s * np.array([-0.5, 0.6, -0.1, 0.5]), where="post", **g)

    E = D["fig1"]
    w, ks, kq, lev, qn, r = np.array(E["w"]), np.array(E["ks"]), np.array(E["kq"]), E["level"], E["q"], E["r"]
    M = len(w)
    kn = np.arange(0, M, r)
    sat = w >= lev - 1e-9
    kk = kn[~sat[kn]]
    kh = kn[sat[kn]]
    # ---- layers of the example
    SX, SW, SY, SH = [0.945, 2.125, 3.305, 4.485], 0.925, 1.645, 0.895
    lo, hi = -2.02, 1.85
    Y = lambda v: SY + 0.285 + (np.asarray(v) - lo) / (hi - lo) * 0.455
    X = lambda i, x0: x0 + 0.07 + np.asarray(i) / (M - 1) * (SW - 0.14)
    MID = SY + 0.485
    for (nm, c), x0 in zip((("Received", PLUM), ("1 removed", BRICK), ("2 removed", OCHRE), ("3 removed", FOREST)), SX):
        card(x0, SY, SW, SH, c, z=3)
        txt(x0 + SW / 2, SY + SH - 0.082, nm, ink(c), 8.8, w="semibold")

    def line(xs, ys, c, **k):
        ax.plot(xs, ys, color=c, zorder=5, solid_capstyle="round", solid_joinstyle="round", **k)

    x0 = SX[0]
    ax.plot([x0 + 0.05, x0 + SW - 0.05], [Y(lev)] * 2, color=PLUM, lw=0.7, ls=(0, (3, 2)), alpha=0.8, zorder=4)
    line(X(np.arange(M), x0), Y(w), INK, lw=1.0)
    ax.scatter(X(np.flatnonzero(sat), x0), Y(w[sat]), s=4.2, color=PLUM, zorder=6, lw=0)
    x0 = SX[1]
    line(X(np.arange(M), x0), Y(np.where(sat, np.nan, w)), INK, lw=0.8, alpha=0.5)
    ax.scatter(X(np.flatnonzero(~sat), x0), Y(w[~sat]), s=2.6, color=BRICK, zorder=6, lw=0)
    ax.scatter(X(np.flatnonzero(sat), x0), Y(w[sat]), s=4.5, fc="white", ec=light(PLUM, 0.6), lw=0.5, zorder=6)
    ax.scatter(X(kk, x0), Y(w[kk]), s=12, fc="white", ec=BRICK, lw=0.95, zorder=7)
    x0 = SX[2]
    for v in np.arange(np.ceil(lo / qn), hi / qn) * qn:
        ax.plot([x0 + 0.05, x0 + SW - 0.05], [Y(v)] * 2, color=light(OCHRE, 0.42), lw=0.5, zorder=4)
    line(X(kk, x0), Y(w[kk]), light(INK, 0.35), lw=0.7)
    ax.scatter(X(kk, x0), Y(w[kk]), s=12, color=OCHRE, zorder=7, lw=0.5, ec="white")
    ax.scatter(X(kh, x0), Y(w[kh]), s=10, fc="white", ec=light(PLUM, 0.6), lw=0.6, zorder=6)
    x0 = SX[3]
    ax.fill_between(X(kn, x0), Y(kq - qn / 2), Y(kq + qn / 2), color=FOREST, alpha=0.16, lw=0, zorder=4)
    line(X(kn, x0), Y(ks), FOREST, lw=1.1)
    ax.scatter(X(kk, x0), Y(kq[~sat[kn]]), s=7, color=dark(FOREST, 0.9), zorder=7, lw=0)
    for x0, h_, s_, c_ in (
        (SX[0], 0.058, "$\\delta$", PLUM),
        (SX[1], 0.058, "$\\delta$", BRICK),
        (SX[2], 0.058, "$\\delta$", OCHRE),
        (SX[3], 0.455 * qn / (hi - lo) * 2, "$q$", FOREST),
    ):
        xb, yb = x0 + SW - 0.10, SY + 0.305
        ax.plot([xb, xb], [yb, yb + h_], color=ink(c_), lw=0.95, zorder=8)
        [ax.plot([xb - 0.024, xb + 0.024], [yb + u_] * 2, color=ink(c_), lw=0.95, zorder=8) for u_ in (0, h_)]
        txt(
            xb - 0.083,
            yb + h_ / 2,
            s_,
            ink(c_),
            8.4,
            path_effects=[pe.withStroke(linewidth=2.6, foreground=light(c_, 0.055))],
        )
    d2 = np.r_[1, np.abs(np.diff(w, 2)), 1]
    on = (d2 < 1e-9) & ~sat
    lat = np.ones(len(kn), bool)
    lat[sat[kn]] = False

    def strips(x0, rows):
        for j, (m, c) in enumerate(rows):
            yy = SY + 0.162 - j * 0.092
            n = len(m)
            ax.add_patch(Rectangle((x0 + 0.07, yy), SW - 0.14, 0.062, fc="white", ec=light(c, 0.35), lw=0.35, zorder=4))
            for i in np.flatnonzero(m):
                ax.add_patch(
                    Rectangle(
                        (x0 + 0.07 + (SW - 0.14) * i / n, yy), (SW - 0.14) / n * 0.82, 0.062, fc=c, ec="none", zorder=5
                    )
                )

    strips(SX[0], [(sat, PLUM), (on, BRICK)])
    strips(SX[1], [(on, BRICK), (sat, light(PLUM, 0.5))])
    strips(SX[2], [(lat, OCHRE), (sat[kn], light(PLUM, 0.5))])
    strips(SX[3], [(np.zeros(len(kn), bool), FOREST), (sat[kn], light(PLUM, 0.5))])
    PX = [(SX[i] + SW + SX[i + 1]) / 2 for i in range(3)]
    PO = ["CLIP", "LIN", "QUANT"]
    arrow = lambda a, b, y, c: ax.add_patch(
        FancyArrowPatch(
            (a, y),
            (b, y),
            arrowstyle="simple,head_width=5.4,head_length=3.6,tail_width=2.1",
            fc=c,
            ec="none",
            zorder=6,
            shrinkA=0,
            shrinkB=0,
        )
    )
    for i, (p, o) in enumerate(zip(PX, PO)):
        arrow(SX[i] + SW + 0.005, SX[i + 1] - 0.005, MID, light(OPC[o], 0.6))
        chip(p, SY + 0.72, o)
    # ---- unknown path
    zone(0.035, SY - 0.045, 0.745, SH + 0.05, STEEL, "Unknown", "center")
    for i, (nm, c) in enumerate((("sensor", STEEL), ("firmware", OCHRE), ("gateway", BRICK), ("cloud", PLUM))):
        y = SY + 0.622 - 0.19 * i
        card(0.09, y - 0.074, 0.635, 0.148, c, fill=0.09, r=0.045, z=3)
        txt(0.4075, y - 0.003, nm, ink(c))
        if i:
            ax.plot([0.4075] * 2, [y + 0.074, y + 0.116], color=light(INK, 0.55), lw=0.9, zorder=2.6)
    arrow(0.785, SX[0] - 0.005, MID, INK)
    # ---- trace bank
    BX, BY, BW, BH = 0.035, 0.035, 2.725, 1.315
    top = BY + BH
    zone(BX, BY, BW, BH, NAVY, "Trace measurements")
    txt(BX + BW - 0.07, top - 0.109, "left by each operation", SUB, ha="right")
    cw, chh = 0.605, 0.465
    gx = [BX + 0.065 + i * (cw + 0.059) for i in range(4)]
    gy = [BY + 0.655, BY + 0.055]
    G = {}

    def mini(i, j, c, name):
        x, y = gx[i], gy[j]
        card(x, y, cw, chh, c, z=3, r=0.04)
        txt(x + cw / 2, y + 0.074, name, ink(c))
        G[name] = (x, y, c)
        return lambda a: x + 0.06 + np.asarray(a) * (cw - 0.12), lambda b: y + 0.16 + np.asarray(b) * (chh - 0.215)

    g = dict(zorder=5, solid_capstyle="round", solid_joinstyle="round")
    a, b = mini(0, 0, OPC["HOLD"], "repeats")
    v = [0.2, 0.75, 0.45, 0.95, 0.3]
    ax.step(a(np.arange(6) / 5), b(v + [v[-1]]), where="post", color=OPC["HOLD"], lw=1.25, **g)
    [
        ax.scatter(
            a((i + np.array([0.15, 0.5, 0.85])) / 5),
            b([v[i]] * 3),
            s=3.2,
            color=dark(OPC["HOLD"], 0.75),
            zorder=6,
            lw=0,
        )
        for i in range(5)
    ]
    a, b = mini(1, 0, OPC["LIN"], "lines")
    kx, ky, xx = np.array([0, 0.33, 0.66, 1]), np.array([0.1, 0.9, 0.3, 0.8]), np.linspace(0, 1, 13)
    ax.plot(a(kx), b(ky), color=OPC["LIN"], lw=0.95, **g)
    ax.scatter(a(xx), b(np.interp(xx, kx, ky)), s=3.2, color=OPC["LIN"], zorder=6, lw=0)
    ax.scatter(a(kx), b(ky), s=10, fc="white", ec=OPC["LIN"], lw=0.9, zorder=7)
    a, b = mini(2, 0, OPC["QUANT"], "grid")
    [ax.plot(a([0, 1]), b([v, v]), color=light(OPC["QUANT"], 0.5), lw=0.6, zorder=4) for v in np.linspace(0, 1, 5)]
    xx = np.linspace(0.03, 0.97, 11)
    ax.scatter(a(xx), b(np.round((0.5 + 0.45 * np.sin(xx * 7)) * 4) / 4), s=6.2, color=OPC["QUANT"], zorder=6, lw=0)
    a, b = mini(3, 0, OPC["CLIP"], "level")
    xx = np.linspace(0, 1, 80)
    f = 0.5 + 0.55 * np.sin(xx * 11 - 0.6)
    ax.plot(a(xx), b(np.clip(f, 0, None)), color=light(OPC["CLIP"], 0.5), lw=0.8, ls=(0, (1.5, 1.2)), zorder=4)
    ax.plot(a(xx), b(np.clip(f, 0, 0.74)), color=OPC["CLIP"], lw=1.25, **g)
    a, b = mini(0, 1, OPC["MA"], "spectrum")
    xx = np.linspace(0.001, 1, 200)
    f = np.abs(np.sin(np.pi * xx * 3.6) / (3.6 * np.sin(np.pi * xx / 2) + 1e-9))
    f = np.clip(1 + np.log10(np.clip(f / f.max(), 1e-2, 1)) / 2, 0, 1)
    ax.fill_between(a(xx), b(0), b(f), color=OPC["MA"], alpha=0.16, lw=0, zorder=4)
    ax.plot(a(xx), b(f), color=OPC["MA"], lw=1.05, **g)
    a, b = mini(1, 1, OPC["EMA"], "decay")
    [
        ax.vlines(
            a((i * 5 + np.arange(5) + 0.5) / 15),
            b(0),
            b(np.exp(-np.arange(5) * 0.62) * [0.95, 0.7, 0.85][i]),
            color=OPC["EMA"],
            lw=1.6,
            zorder=5,
        )
        for i in range(3)
    ]
    a, b = mini(2, 1, OPC["GAP"], "gap ends")
    ax.plot(a([0, 1]), b([0.8, 0.8]), color=OPC["CLIP"], lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax.plot(a([0, 0.35, 0.6]), b([0.1, 0.32, 0.8]), color=OPC["GAP"], lw=1.15, **g)
    ax.plot(a([0.6, 0.8, 1]), b([0.8, 0.8, 0.35]), color=OPC["GAP"], lw=1.15, **g)
    ax.scatter(a([0.35, 0.4833, 0.6]), b([0.32, 0.576, 0.8]), s=6, color=OPC["GAP"], zorder=6, lw=0)
    ax.plot(a([0.6, 0.70]), b([0.8, 1.0]), color=light(OPC["GAP"], 0.7), lw=0.9, ls=(0, (1.2, 1.2)), zorder=4)
    a, b = mini(3, 1, OPC["MED"], "median")
    xx = np.linspace(0.02, 0.98, 9)
    v = np.array([0.18, 0.30, 0.26, 0.45, 0.95, 0.58, 0.74, 0.70, 0.86])
    m = v.copy()
    m[1:-1] = [np.sort(v[i - 1 : i + 2])[1] for i in range(1, 8)]
    ax.plot(a(xx), b(m), color=OPC["MED"], lw=1.25, **g)
    ch_ = np.abs(m - v) > 0.1
    ax.scatter(a(xx[~ch_]), b(v[~ch_]), s=5, color=OPC["MED"], zorder=6, lw=0)
    ax.scatter(a(xx[ch_]), b(v[ch_]), s=11, fc="white", ec=OPC["MED"], lw=0.9, zorder=7)
    [
        ax.plot([a(x_)] * 2, [b(v_), b(m_)], color=light(OPC["MED"], 0.6), lw=0.8, zorder=5)
        for x_, v_, m_ in zip(xx[ch_], v[ch_], m[ch_])
    ]
    # ---- policy, whose labelled rows are the colour key of the whole figure
    QX, QW = 2.865, 1.23
    zone(QX, BY, QW, BH, PLUM, "Last operation")
    ty = [BY + 1.01, BY + 0.675, BY + 0.335]
    OY = np.linspace(BY + 1.075, BY + 0.085, 9)
    OP9 = ["LIN", "HOLD", "QUANT", "CLIP", "GAP", "MA", "EMA", "MED", "STOP"]
    pr = [0.22, 0.07, 0.16, 0.95, 0.30, 0.09, 0.06, 0.05, 0.12]

    def tree(x, y, s, c):
        L = [(0, 0), (-0.5, -0.5), (0.5, -0.5), (-0.78, -1), (-0.25, -1), (0.25, -1), (0.78, -1)]
        for i, j in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
            ax.plot(
                [x + s * L[i][0], x + s * L[j][0]],
                [y + s * L[i][1], y + s * L[j][1]],
                color=light(c, 0.6),
                lw=0.8,
                zorder=4,
            )
        for k_, (p, q) in enumerate(L):
            ax.add_patch(
                Circle(
                    (x + s * p, y + s * q),
                    0.019 if k_ < 3 else 0.023,
                    fc="white" if k_ < 3 else [OPC[o] for o in ("LIN", "QUANT", "MED", "CLIP")][(k_ - 3) % 4],
                    ec=c if k_ < 3 else "white",
                    lw=0.75,
                    zorder=5,
                )
            )

    for y in ty:
        tree(QX + 0.235, y, 0.2, PLUM)
        for yo, o in zip(OY, OP9):
            ax.plot([QX + 0.405, QX + 0.515], [y - 0.10, yo], color=light(OPC.get(o, INK), 0.5), lw=0.4, zorder=3)
    for y, o, p in zip(OY, OP9, pr):
        c = OPC.get(o, SUB)
        ax.add_patch(Circle((QX + 0.545, y), 0.033, fc=c if o != "STOP" else "white", ec=c, lw=0.9, zorder=6))
        txt(QX + (0.60 if o != "STOP" else 0.582), y - 0.003, OPS_.get(o, "None"), ink(c), ha="left")
        ax.add_patch(Rectangle((QX + 0.885, y - 0.033), 0.28, 0.066, fc="white", ec=light(c, 0.35), lw=0.4, zorder=4))
        gbar(ax, QX + 0.885, y - 0.033, 0.28 * p, 0.066, c, z=5)
    # ---- inverse operators
    VX, VW = 4.21, 1.205
    zone(VX, BY, VW, BH, FOREST, "Treatment")
    iv = [
        ("keep knots", ("LIN", "HOLD")),
        ("exclude", ("CLIP", "GAP")),
        ("tolerance", ("QUANT",)),
        ("invert filter", ("MA", "EMA")),
        ("keep series", ("MED",)),
    ]
    IY = np.linspace(BY + 1.01, BY + 0.13, 5)
    IP = {}
    for y, (nm, os_) in zip(IY, iv):
        card(VX + 0.06, y - 0.088, VW - 0.12, 0.176, OPC[os_[0]], fill=0.07, r=0.04, z=3)
        txt(VX + 0.335, y - 0.003, nm, ink(OPC[os_[0]]), ha="left")
        for i, o in enumerate(os_):
            ax.add_patch(Circle((VX + 0.13 + i * 0.095, y), 0.033, fc=OPC[o], ec="white", lw=0.5, zorder=6))
            IP[o] = y
    # ---- history tree
    RX, RW = 5.525, 1.58
    RY = 1.265
    zone(RX, RY, RW, SY + SH + 0.005 - RY, BRICK, "")
    f = lambda y: 1.405 + (y - 1.53) * 0.86
    nd = {
        "r": (0.13, 2.06, None),
        "a": (0.56, 2.38, "CLIP"),
        "b": (0.56, 1.96, "LIN"),
        "c": (0.56, 1.53, "GAP"),
        "d": (0.91, 2.52, "LIN"),
        "e": (0.91, 2.22, "GAP"),
        "f": (0.91, 1.88, "CLIP"),
        "g": (0.91, 1.53, "QUANT"),
        "h": (1.25, 2.52, "QUANT"),
        "i": (1.25, 2.22, "LIN"),
        "j": (1.25, 1.88, "QUANT"),
        "k": (1.25, 1.53, "MED"),
    }
    nd = {k: (RX + x, f(y), o) for k, (x, y, o) in nd.items()}
    for p, q, l in [
        ("r", "a", 5.0),
        ("r", "b", 2.1),
        ("r", "c", 1.0),
        ("a", "d", 4.4),
        ("a", "e", 1.2),
        ("b", "f", 1.7),
        ("b", "g", 0.7),
        ("c", "g", 0.8),
        ("d", "h", 4.0),
        ("e", "i", 1.0),
        ("f", "j", 1.4),
        ("g", "k", 0.8),
        ("d", "i", 0.7),
        ("f", "h", 0.6),
    ]:
        wire(nd[p][:2], nd[q][:2], light(OPC[nd[q][2]], 0.7), lw=l, vert=False, z=3)
    ax.add_patch(Circle(nd["r"][:2], 0.046, fc="white", ec=INK, lw=1.15, zorder=7))
    [ax.add_patch(Circle((x, y), 0.058, fc=OPC[o], ec="white", lw=0.9, zorder=7)) for x, y, o in nd.values() if o]
    for k_, l in (("h", 4.0), ("i", 1.0), ("j", 1.4), ("k", 0.8)):
        x, y, _ = nd[k_]
        wire((x + 0.056, y), (RX + 1.46, y), light(INK, 0.4), lw=max(l * 0.55, 0.7), vert=False, z=3)
        ax.add_patch(Rectangle((RX + 1.43, y - 0.028), 0.056, 0.056, fc="white", ec=INK, lw=0.95, zorder=7))
    txt(RX + 0.065, SY + SH - 0.075, "History", ink(BRICK), 8.8, "left", w="semibold")
    txt(RX + 0.065, SY + SH - 0.205, "tree", ink(BRICK), 8.8, "left", w="semibold")
    # ---- output
    zone(RX, BY, RW, 1.155, OCHRE, "Recovered history")
    hx = [RX + 0.24, RX + 0.79, RX + 1.34]
    yc = BY + 0.765
    for x, o, p, l in zip(hx, PO[::-1], ("$q$", "$r,\\,\\varphi$", "$\\ell$"), ("round", "interp.", "clip")):
        chip(x, yc, o, r=0.088)
        txt(x, yc - 0.18, l, ink(OPC[o]), w="semibold")
        txt(x, yc - 0.305, p, INK, 8.6)
    for i in range(2):
        ax.add_patch(
            FancyArrowPatch(
                (hx[i] + 0.115, yc),
                (hx[i + 1] - 0.115, yc),
                arrowstyle="-|>",
                mutation_scale=7,
                lw=1.05,
                color=INK,
                zorder=6,
                shrinkA=0,
                shrinkB=0,
            )
        )
    ax.plot([RX + 0.08, RX + RW - 0.08], [BY + 0.355] * 2, color=light(OCHRE, 0.5), lw=0.6, zorder=3)
    yl = BY + 0.18
    [chip(RX + x, yl, o, r=0.07) for x, o in ((0.155, "HOLD"), (0.33, "QUANT"), (0.60, "QUANT"), (0.775, "HOLD"))]
    [ax.plot([RX + 0.435, RX + 0.495], [yl + d_] * 2, color=INK, lw=0.95, zorder=8) for d_ in (-0.022, 0, 0.022)]
    txt(RX + 0.89, yl, "same values", SUB, ha="left")
    # ---- wiring
    LC = [NAVY, STEEL, OPC["EMA"]]
    for i, x0 in enumerate(SX[:3]):
        for j, fx in enumerate((0.30, 0.5, 0.70)):
            q = (BX + 0.42 + 0.78 * j + 0.12 * i, top)
            wire((x0 + SW * fx, SY), q, LC[i], lw=0.85, a=0.8, z=1.2 + 0.05 * i, bend=0.35 + 0.12 * i)
            tip((q[0], q[1] - 0.01), (0, -1), LC[i])
    bus = {
        n_: BY + 0.5365 + 0.0148 * i
        for i, n_ in enumerate(("gap ends", "decay", "spectrum", "repeats", "lines", "grid"))
    }
    tgt = {
        "level": ty[0] + 0.02,
        "grid": ty[0] - 0.085,
        "lines": ty[0] - 0.19,
        "repeats": ty[1] + 0.02,
        "gap ends": ty[1] - 0.085,
        "decay": ty[1] - 0.19,
        "spectrum": ty[2] + 0.02,
        "median": ty[2] - 0.10,
    }
    for nm, (x, y, c) in G.items():
        e = (QX + 0.032, tgt[nm])
        if nm in ("level", "median"):
            wire((x + cw, y + chh / 2), e, c, lw=1.0, vert=False, z=2.4)
        else:
            yb = bus[nm]
            xs = x + cw * (0.32 + 0.12 * (list(G).index(nm) % 4))
            ya = y if yb < y else y + chh
            xe = BX + BW - 0.03
            ax.plot([xs, xs, xe], [ya, yb, yb], color="white", lw=1.6, zorder=2.29)
            ax.plot([xs, xs, xe], [ya, yb, yb], color=c, lw=0.8, zorder=2.3)
            ax.add_patch(Circle((xs, ya), 0.013, fc=c, ec="none", zorder=4))
            wire((xe, yb), e, c, lw=0.85, vert=False, z=2.4)
        ax.add_patch(Circle(e, 0.013, fc=c, ec="none", zorder=5))
    for y, o in zip(OY, OP9):
        if o != "STOP":
            wire(
                (QX + 1.17, y),
                (
                    VX + 0.06,
                    IP[o] + (0.03 if o in ("LIN", "CLIP", "MA") else -0.03 if o in ("HOLD", "GAP", "EMA") else 0),
                ),
                OPC[o],
                lw=1.8 if o == "CLIP" else 0.9,
                vert=False,
                z=2.4,
            )
    for i, (p, o, k_) in enumerate(zip(PX, PO, ("a", "d", "h"))):
        yt = H - 0.022 - 0.036 * i
        xe, ye = nd[k_][:2]
        q = 0.045
        path(
            [(p, SY + 0.802), (p, yt - q), (p, yt), (p + q, yt), (xe - q, yt), (xe, yt), (xe, yt - q), (xe, ye + 0.07)],
            [1, 2, 3, 3, 2, 3, 3, 2],
            OPC[o],
            1.05,
            6.5,
            (0, (3.2, 1.3)),
        )
        tip((xe, ye + 0.062), (0, -1), OPC[o], z=8, s=0.044)
        xq = QX + 0.36 + 0.25 * i
        path(
            [(p, MID - 0.055), (p, SY - 0.015), (p, SY - 0.13 - 0.03 * i), (xq, top + 0.14 - 0.03 * i), (xq, top)],
            [1, 2, 4, 4, 4],
            OPC[o],
            1.2,
            2.2,
        )
        tip((p, MID - 0.042), (0, 1), OPC[o])
        wire(
            (VX + 0.25 + 0.33 * i, top),
            (SX[i + 1] + SW * 0.86, SY),
            light(FOREST, 0.85),
            lw=1.0,
            z=2.0,
            bend=0.62 - 0.14 * i,
            arrow=True,
            ls=(0, (3.2, 1.4)),
        )
    wire((SX[3] + SW + 0.005, MID), (RX + 0.08, nd["r"][1]), INK, lw=1.15, vert=False, z=4, arrow=True)
    wire((RX + RW / 2, RY), (RX + RW / 2, BY + 1.16), INK, lw=1.2, z=5, arrow=True)
    return S.save("fig1_method")


# ================================================================ Fig. 2, traces and identifiability
def fig2(D):
    H = 2.42
    S = Sheet(H)
    yb = 0.35
    E = D["fig2"]
    n = 64
    t = np.arange(n)
    cw, ch, gx, gy = 1.17, 0.392, 0.06, 0.155
    HY = H - 0.135
    for i, o in enumerate(("HOLD", "LIN", "QUANT", "CLIP", "GAP", "MED", "MA", "EMA")):
        ax = S.ax(0.05 + (i % 2) * (cw + gx), H - 0.185 - (i // 2 + 1) * (ch + gy), cw, ch)
        e = E["examples"][o]
        z = np.array(e["z"])
        m = np.array(e["mark"]) > 0
        c = OPC[o]
        v = np.r_[z, e["raw"] if e["raw"] is not None and o in ("GAP", "CLIP", "MA", "EMA", "MED") else z]
        lo, hi = v.min(), v.max()
        p = 0.13 * (hi - lo)
        ax.set_xlim(-1, n)
        ax.set_ylim(lo - p, hi + p)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(light(c, 0.055))
        [s.set_visible(False) for s in ax.spines.values()]
        k = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        [ax.axvspan(a - 0.5, b - 0.5, color=c, alpha=0.15, lw=0) for a, b in zip(k[::2], k[1::2])]
        if e["raw"] is not None and o in ("GAP", "CLIP", "MA", "EMA", "MED"):
            ax.plot(t, e["raw"], color=light(INK, 0.42), lw=0.75, ls=(0, (3, 1)))
        if o == "QUANT":
            [ax.axhline(v, color=light(c, 0.5), lw=0.4, zorder=0) for v in np.unique(z)]
        ax.plot(
            t,
            z,
            color=dark(c, 0.85),
            lw=1.15,
            drawstyle="steps-post" if o == "HOLD" else "default",
            solid_joinstyle="round",
        )
        ax.scatter(t[m], z[m], s=4.2, color=c, lw=0, zorder=5)
        ax.annotate(
            OPN[o],
            (0, 1),
            xytext=(0.5, 1),
            xycoords="axes fraction",
            textcoords="offset points",
            fontsize=SMALL,
            fontweight="medium",
            color=ink(c),
            va="bottom",
        )
    S.head(0.05, HY, "a", "Traces left in the output")
    C = np.array(E["commute"], float)
    od = ["MED", "QUANT", "CLIP", "HOLD", "LIN", "GAP", "MA", "EMA"]
    ix = [E["ops"].index(o) for o in od]
    ax = S.ax(2.87, yb, 1.76, H - 0.205 - yb)
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(7.5, -0.5)
    for i in range(8):
        for j in range(8):
            v = C[ix[i], ix[j]]
            if i == j:
                tile(ax, j, i, light(OPC[od[i]], 0.38))
                continue
            if np.isnan(v):
                ax.plot([j - 0.14, j + 0.14], [i, i], color=light(INK, 0.38), lw=0.9)
                continue
            tile(ax, j, i, BLU(0.10 + 0.90 * v))
            if v >= 0.005:
                ax.text(j, i + 0.03, f"{100*v:.0f}", ha="center", va="center", fontsize=SMALL)
            else:
                ax.scatter(j, i, s=3, color=light(INK, 0.5), zorder=3, lw=0)
    ax.set_xticks(range(8), [OPS_[o] for o in od], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(8), [OPS_[o] for o in od])
    bare(ax)
    S.head(2.59, HY, "b", "Same values if reversed (%)")
    ax = S.ax(4.86, H - 0.205 - 0.70, 2.24, 0.70)
    r = 4
    k = np.array(E["knots"])
    u = np.repeat(k, r)
    a = np.convolve(u, np.ones(r) / r, "valid")
    lin = np.interp(np.arange(len(a)) / r, np.arange(len(k)), k)
    t = np.arange(len(u))
    ax.fill_between(t, u, u.min() - 0.5, step="post", color=light(OPC["HOLD"], 0.15), lw=0)
    ax.step(t, u, where="post", color=OPC["HOLD"], lw=1.0, ls=(0, (4, 1)))
    ax.plot(np.arange(len(a)) + r - 1, a, color=light(OPC["MA"], 0.6), lw=3.2, solid_capstyle="round")
    ax.scatter(np.arange(len(a)) + r - 1, lin, s=5, color=OPC["LIN"], zorder=5, lw=0)
    ax.set_xlim(0, len(u) - 0.5)
    ax.set_ylim(u.min() - 0.25, u.max() + 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(
        [
            Line2D([], [], color=OPC["HOLD"], lw=1.2, ls=(0, (3, 1))),
            Line2D([], [], color=light(OPC["MA"], 0.6), lw=3.0),
            Line2D([], [], color=OPC["LIN"], marker="o", ms=2.6, lw=0),
        ],
        ["hold", "then avg.", "interp."],
        loc="upper right",
        bbox_to_anchor=(1.01, 1.10),
        ncol=3,
        borderaxespad=0,
        columnspacing=0.8,
        handlelength=1.25,
        handletextpad=0.4,
    )
    S.head(4.80, HY, "c", "Hold + average = interpolate")
    V = E["survival"]
    Z = np.array(V["detect"])
    G = np.array(V["step"])
    lg = np.log10(G)
    dx = lg[1] - lg[0]
    nr = len(V["ratio"])
    hd = 0.87
    ax = S.ax(5.15, yb, 1.63, hd)
    m = ax.pcolormesh(
        np.r_[lg - dx / 2, lg[-1] + dx / 2], np.arange(nr + 1) - 0.5, Z, cmap=SEQ, vmin=0, vmax=1, lw=0, rasterized=True
    )
    cv = E["curve"]
    ry = np.interp([c_[0] for c_ in cv], V["ratio"], np.arange(nr))
    bx = np.log10([c_[1] for c_ in cv])
    ax.plot(bx, ry, color="white", lw=2.8, zorder=4)
    ax.plot(bx, ry, color=NAVY, lw=1.5, zorder=5)
    c2 = E["curve_measured"]
    ry2 = np.interp([c_[0] for c_ in c2], V["ratio"], np.arange(nr))
    bx2 = np.log10([c_[1] for c_ in c2])
    ax.plot(bx2, ry2, color="white", lw=2.4, zorder=4)
    ax.plot(bx2, ry2, color=NAVY, lw=1.2, ls=(0, (2.2, 1.2)), zorder=5)
    ax.set_xlim(lg[0] - dx / 2, lg[-1] + dx / 2)
    ax.set_ylim(-0.5, nr - 0.5)
    ax.set_xticks(np.log10([0.1, 0.3, 1, 3, 10]), ["0.1", "0.3", "1", "3", "10"])
    ax.set_yticks([0, 2, 4, 6], [V["ratio"][i] for i in (0, 2, 4, 6)])
    ax.set_xlabel("Rounding step / knot curvature", labelpad=1)
    ax.set_ylabel("Ratio $r$")
    S.head(4.80, yb + hd + 0.07, "d", "Interpolation under rounding")
    cb = S.fig.colorbar(m, cax=S.ax(6.83, yb, 0.065, hd))
    cb.set_ticks([0, 0.5, 1], labels=["0", "50", "100"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, pad=1.2)
    return S.save("fig2_traces")


NM = {
    "QUANT": "Quant",
    "One-step": "Single pass",
    "Catch22": "Catch22+GBM",
    "Mantis": "Mantis-8M",
    "Sequence network": "Sequence net",
}
halo = [pe.withStroke(linewidth=2.2, foreground="white")]
b2 = "One-step"


def lab(ax, x, y, s, c, **k):
    ax.text(x, y, s, color=ink(c), fontsize=SMALL, path_effects=halo, zorder=9, **k)


# ================================================================ Fig. 3, main comparison
def fig3(D):
    H = 2.44
    S = Sheet(H)
    R = D["main"]
    M = R["methods"]
    ms = [
        m
        for m in M
        if m in ("One-step", "Sequence network", "Hydra", "ResNet-1D", "MultiRocket", "Constrained CNN", "Mantis")
    ]
    ms = ["PEEL"] + sorted(ms, key=lambda m: -M[m]["chain"])
    n = len(ms)
    HY = H - 0.135
    y0 = 0.20
    hh = H - 0.20 - y0
    od = ["LIN", "HOLD", "QUANT", "GAP", "CLIP", "MED", "MA", "EMA"]
    ix = [R["ops"].index(o) for o in od]
    V = np.array([[M[m]["auroc"][i] for i in ix] + [M[m]["mean_auroc"]] for m in ms])
    ax = S.ax(1.05, y0, 2.70, hh)
    f = lambda v: np.clip((v - 0.5) / 0.5, 0, 1) ** 1.35
    for i in range(n):
        for j in range(9):
            x = j + (0.18 if j == 8 else 0)
            tile(ax, x, i, SEQ(f(V[i, j])))
            ax.text(
                x,
                i + 0.05,
                ("%.3f" % V[i, j]).lstrip("0"),
                ha="center",
                va="center",
                fontsize=SMALL,
                fontweight="bold" if round(V[i, j], 3) >= round(V[:, j].max(), 3) else "normal",
            )
    ax.set_xlim(-0.5, 8.68)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n), [NM.get(m, m) for m in ms])
    ax.set_xticks(list(range(8)) + [8.18], [OPS_[o] for o in od] + ["Mean"])
    bare(ax)
    S.head(0.04, HY, "a", "Detection of each operation (AUROC)")
    hc = 0.70
    yt = H - 0.20 - hc
    ax = S.ax(4.26, yt, 1.17, hc)
    K = np.arange(4)
    P = [R["recall"]["PEEL"][str(k)][0] for k in K]
    Q = [R["recall"][b2][str(k)][0] for k in K]
    ax.fill_between(K, Q, P, color=light(BRICK, 0.12), lw=0, zorder=1)
    glow(ax, K, Q, OCHRE, lw=1.5, marker="s", ms=3.5, mec="white", mew=0.4, ls=(0, (4, 1.3)))
    glow(ax, K, P, BRICK, lw=1.8, marker="o", ms=4.1, mec="white", mew=0.5)
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylim(0.5, 1.02)
    ax.set_yticks([0.5, 0.75, 1], ["50", "75", "100"])
    ax.set_xticks(K)
    ax.set_xlabel("Later operations", labelpad=0.5)
    ax.set_ylabel("Found (%)", labelpad=1, fontsize=SMALL)
    lab(ax, 3.1, 0.845, "PEEL", BRICK, ha="right", fontweight="semibold")
    lab(ax, 1.75, 0.60, "single pass", OCHRE, ha="right", fontweight="semibold")
    S.head(3.90, HY, "b", "Single operations")
    ax = S.ax(5.94, yt, 1.17, hc)
    K = np.arange(5)
    [
        ax.plot(K, M[m]["depth"], color=light(STEEL, 0.65), lw=0.75, ls=(0, (1.2, 1)), zorder=2)
        for m in ms
        if m not in ("PEEL", b2)
    ]
    under(ax, K, M["PEEL"]["depth"], 0, BRICK, a=0.14)
    glow(ax, K, M[b2]["depth"], OCHRE, lw=1.5, marker="s", ms=3.5, mec="white", mew=0.4, ls=(0, (4, 1.3)))
    glow(ax, K, M["PEEL"]["depth"], BRICK, lw=1.8, marker="o", ms=4.1, mec="white", mew=0.5)
    ax.set_xlim(-0.2, 4.2)
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_xticks(K)
    ax.set_xlabel("Chain length", labelpad=0.5)
    ax.set_ylabel("Recovery (%)", labelpad=1, fontsize=SMALL)
    lab(ax, 1.15, 0.42, "others", STEEL)
    S.head(5.62, HY, "c", "Whole histories")
    ax = S.ax(4.26, y0, 2.85, 0.70)
    dn = R["domains"]
    o = np.argsort([-M["PEEL"]["domain_full"][i] for i in range(8)])
    LN = dict(
        vibration="Vibr.",
        airquality="Air",
        motion="Motion",
        load="Load",
        hydraulic="Hydr.",
        microclimate="Clim.",
        gas="Gas",
        traffic="Traffic",
    )
    for x, i in enumerate(o):
        for dx, m, c, h_ in ((-0.19, "PEEL", BRICK, None), (0.19, b2, OCHRE, "////")):
            v = M[m]["domain_full"][i]
            g = np.linspace(0, 1, 64)[:, None, None]
            ax.imshow(
                1 - (1 - np.array(to_rgb(c))) * (0.35 + 0.65 * g),
                extent=(x + dx - 0.17, x + dx + 0.17, 0, v),
                aspect="auto",
                origin="lower",
                zorder=3,
            )
            if h_:
                ax.add_patch(Rectangle((x + dx - 0.17, 0), 0.34, v, fc="none", ec="white", hatch=h_, lw=0, zorder=4))
        ax.text(
            x - 0.19,
            M["PEEL"]["domain_full"][i] + 0.03,
            "%.0f" % (100 * M["PEEL"]["domain_full"][i]),
            ha="center",
            va="bottom",
            fontsize=SMALL,
            color=ink(BRICK),
        )
        ax.text(
            x + 0.23,
            M[b2]["domain_full"][i] + 0.03,
            "%.0f" % (100 * M[b2]["domain_full"][i]),
            ha="center",
            va="bottom",
            fontsize=SMALL,
            color=ink(OCHRE),
        )
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(8), [LN[dn[i]] for i in o])
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_yticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_ylabel("Full (%)", labelpad=1, fontsize=SMALL)
    S.head(3.90, y0 + 0.70 + 0.075, "d", "Histories with all parameters, by domain")
    return S.save("fig3_main")


# ================================================================ Fig. 4, parts and operating range
def fig4(D):
    H = 2.40
    S = Sheet(H)
    M = D["main"]["methods"]
    HY = H - 0.135
    y0 = 0.345
    hh = H - 0.20 - y0
    AB = {
        "no undoing": "removal",
        "no repeats or lines": "repeats, lines",
        "no extremes": "extreme level",
        "no lattice": "common step",
        "no spectral nulls": "spectral nulls",
        "no decay ratio": "decay ratio",
        "no masking": "exclusion",
        "no step tolerance": "rounding tol.",
        "no storage step": "storage step",
        "no filter inversion": "filter inversion",
    }
    TR = ("no repeats", "no extremes", "no lattice", "no spectral", "no decay")
    ab = sorted([(k, 100 * M[k]["gap0"]) for k in AB], key=lambda t: t[1])
    n = len(ab)
    lo = min(d for _, d in ab)
    ax = S.ax(1.02, y0, 1.20, hh)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(lo * 1.46, 0.22)
    g_ = np.linspace(1, 0.28, 100)[None, :, None]
    for i, (k, d) in enumerate(ab):
        tr = k.startswith(TR)
        c = OCHRE if tr else BRICK
        ax.imshow(1 - (1 - np.array(to_rgb(c))) * g_, extent=(d, 0, i - 0.38, i + 0.38), aspect="auto", zorder=3)
        ax.text(d - 0.4, i + 0.04, f"{d:.1f}".replace("-", "−"), ha="right", va="center", fontsize=SMALL)
        if not tr:
            ax.add_patch(Rectangle((d, i - 0.38), -d, 0.76, fc="none", ec="white", hatch="////", lw=0, zorder=4))
    ax.axvline(0, color=INK, lw=0.7, zorder=5)
    ax.set_xticks([-20, -10, 0], ["−20", "−10", "0"])
    ax.set_yticks(range(n), [AB[t[0]] for t in ab])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change (points)", labelpad=0.5)
    S.head(0.04, HY, "a", "Part left out")
    W = D["wide"]
    ST = {
        "MultiRocket": (STEEL, "D", 1.3, (0, (1.3, 1.1))),
        "one": (OCHRE, "s", 1.45, (0, (4, 1.3))),
        "PEEL": (BRICK, "o", 1.9, "-"),
    }
    hc = 0.64
    w = 1.21
    X0 = [2.72, 4.27, 5.82]
    Y1 = H - 0.20 - hc
    W = W + [
        dict(r, test="noise") for r in W if r["test"] == "storage" and r["value"] == 0
    ]  # the same windows without added errors

    def curve(t, m):
        v = sorted({r["value"] for r in W if r["test"] == t})
        return v, np.array(
            [
                (
                    np.mean(q)
                    if (q := [r["chain"] for r in W if r["test"] == t and r["method"] == m and r["value"] == z])
                    else np.nan
                )
                for z in v
            ]
        )

    def panel(x, y, t, xt, xl, l, ti, yl, data=None, w=1.21):
        ax = S.ax(x, y, w, hc)
        [ax.axhline(z, color=HAIR, lw=0.55, zorder=0) for z in (0.5, 1)]
        for m, (c, mk, lw, ls) in ST.items():
            v, u = data[m] if data else curve(t, m)
            u = np.asarray(u, float)
            g = ~np.isnan(u)
            X = np.arange(len(v))
            if g.sum() < 2:
                continue
            if m == "PEEL":
                under(ax, X[g], u[g], 0, c, a=0.16)
            glow(ax, X[g], u[g], c, lw=lw, marker=mk, ms=3.9 if m == "PEEL" else 3.3, mec="white", mew=0.4, ls=ls)
        ax.set_xticks([i for i, z in enumerate(v) if xt(z)], [xt(z) for z in v if xt(z)])
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1], ["0", "50", "100"] if yl else [])
        ax.tick_params(axis="y", length=2.4 if yl else 0)
        ax.set_xlim(-0.25, len(v) - 0.75)
        ax.set_xlabel(xl, labelpad=0.5)
        S.head(x - (0.32 if yl else 0.10), y + hc + 0.065, l, ti)
        if yl:
            ax.set_ylabel("Recovery (%)", labelpad=2.6, fontsize=SMALL)
        return ax

    pw = lambda E: (
        lambda z: (
            "0" if z == 0 else ("$10^{%d}$" % round(np.log10(z)) if any(s and abs(z / s - 1) < 1e-6 for s in E) else "")
        )
    )
    s_ = lambda z: str(z)
    ax = panel(X0[0], Y1, "", s_, "Chain length", "b", "Longer chains", True, D["bylen"], w=1.98)
    lab(ax, 5.1, 0.62, "PEEL", BRICK, ha="right", fontweight="semibold")
    lab(ax, 2.05, 0.20, "MultiRocket", STEEL, ha="left")
    ax = panel(
        5.05,
        Y1,
        "noise",
        pw((0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)),
        "Added error / s.d.",
        "c",
        "Small errors",
        False,
        w=1.98,
    )
    lab(ax, -0.05, 0.36, "single pass", OCHRE, fontweight="semibold")
    panel(X0[0], y0, "ratio", s_, "Upsampling ratio $r$", "d", "Untrained ratios", True)
    panel(X0[1], y0, "length", s_, "Window length $n$", "e", "Window length", False)
    ax = S.ax(X0[2], y0, w, hc)
    [ax.axhline(z, color=HAIR, lw=0.55, zorder=0) for z in (0.5, 1)]
    cv, sa = np.array(D["cover"][0]), np.array(D["cover"][1])
    g = cv > 0.02
    under(ax, cv[g], sa[g], 0, BRICK, a=0.16)
    glow(ax, cv[g], sa[g], BRICK, lw=1.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_yticks([])
    ax.set_xlabel("Windows kept (%)", labelpad=0.5)
    S.head(X0[2] - 0.10, y0 + hc + 0.065, "f", "Confidence")
    return S.save("fig4_range")


# ================================================================ Fig. 5, collections that played no part in the design
def fig5(D):
    H = 1.98
    S = Sheet(H)
    F = D["field"]
    HY = H - 0.135
    SH = {
        "Beijing PM2.5": "Beijing",
        "Metro Traffic": "Metro",
        "Bike Sharing": "Bike",
        "Household": "House",
        "Seoul Bike": "Seoul",
        "Appliances": "Applianc.",
        "Occupancy": "Occup.",
        "Air Quality": "Air Qual.",
        "METR-LA": "METR-LA",
    }
    ds = sorted(F["sets"], key=lambda d: -F["sets"][d]["PEEL"])
    y0 = 0.60
    hh = H - 0.21 - y0
    ax = S.ax(0.40, y0, 4.06, hh)
    for x, d in enumerate(ds):
        p, q = F["sets"][d]["PEEL"], F["sets"][d]["one"]
        ax.axvspan(x - 0.42, x + 0.42, color=PAPER, lw=0, zorder=0)
        ax.plot([x, x], [q, p], color=light(BRICK, 0.45), lw=3.6, solid_capstyle="butt", zorder=2)
        ax.scatter(x, q, s=20, color=OCHRE, marker="s", ec="white", lw=0.5, zorder=4)
        ax.scatter(x, p, s=27, color=BRICK, ec="white", lw=0.5, zorder=5)
    ax.set_xlim(-0.55, 17.55)
    ax.set_ylim(0.35, 0.93)
    ax.set_yticks([0.4, 0.6, 0.8], ["40", "60", "80"])
    ax.set_xticks(range(18), [SH.get(d, d) for d in ds], rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("Recovery rate (%)", labelpad=1)
    ax.scatter([11.6], [0.885], s=27, color=BRICK, ec="white", lw=0.5)
    ax.text(12.0, 0.885, "PEEL", va="center", fontsize=SMALL, color=ink(BRICK), fontweight="semibold")
    ax.scatter([14.4], [0.885], s=20, color=OCHRE, marker="s", ec="white", lw=0.5)
    ax.text(14.8, 0.885, "single pass", va="center", fontsize=SMALL, color=ink(OCHRE), fontweight="semibold")
    S.head(0.04, HY, "a", "Eighteen public collections")
    U = F["under"]
    od = ["none", "CLIP", "GAP", "EMA", "QUANT", "MA", "MED"]
    ax = S.ax(4.98, y0, 2.13, hh)
    MS = [("PEEL", BRICK, None), ("one", OCHRE, "////"), ("line", STEEL, "....")]
    for x, o in enumerate(od):
        for j, (m, c, h_) in enumerate(MS):
            v = U[o][m]
            dx = (j - 1) * 0.29
            g = np.linspace(0, 1, 64)[:, None, None]
            ax.imshow(
                1 - (1 - np.array(to_rgb(c))) * (0.35 + 0.65 * g),
                extent=(x + dx - 0.13, x + dx + 0.13, 0, max(v, 0.004)),
                aspect="auto",
                origin="lower",
                zorder=3,
            )
            if h_:
                ax.add_patch(Rectangle((x + dx - 0.13, 0), 0.26, v, fc="none", ec="white", hatch=h_, lw=0, zorder=4))
    ax.set_xlim(-0.55, 6.55)
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_xticks(range(7), ["none"] + [OPS_[o] for o in od[1:]], rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("Ratio found (%)", labelpad=1)
    S.head(4.62, HY, "b", "Covered interpolation")
    ax.legend(
        [
            Rectangle((0, 0), 1, 1, fc=BRICK),
            Rectangle((0, 0), 1, 1, fc=light(OCHRE, 0.8), ec="white", hatch="////", lw=0),
            Rectangle((0, 0), 1, 1, fc=light(STEEL, 0.8), ec="white", hatch="....", lw=0),
        ],
        ["PEEL", "single pass", "direct test"],
        loc="upper center",
        bbox_to_anchor=(0.42, -0.34),
        ncol=3,
        columnspacing=1.0,
        handlelength=1.0,
        handleheight=0.8,
        handletextpad=0.4,
        borderaxespad=0,
    )
    ax.set_xlabel("")
    return S.save("fig5_unseen")


# ================================================================ Fig. 6, uses of recovered histories
def fig6(D):
    H = 2.52
    S = Sheet(H)
    HY = H - 0.135
    F = D["fig6"]
    c = OPC["LIN"]
    yt = 1.62
    ht = H - 0.20 - yt
    t, y, k = np.array(F["hours"]), np.array(F["temp"]), np.array(F["knot"]) > 0
    ax = S.ax(0.34, yt, 2.16, ht)
    under(ax, t, y, y.min() - 0.6, c, a=0.16)
    ax.plot(t, y, color=light(c, 0.6), lw=1.05)
    ax.scatter(t[~k], y[~k], s=4.4, color=c, lw=0, zorder=4)
    ax.scatter(t[k], y[k], s=16, fc="white", ec=NAVY, lw=1.05, zorder=5, clip_on=False)
    ax.set_xlim(-0.15, t[-1] + 0.15)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.55)
    ax.set_xticks([0, 4, 8, 12])
    ax.set_xlabel("Hours", labelpad=0.5)
    ax.set_yticks([0, 2, 4])
    S.head(0.04, HY, "a", "Outdoor temperature (°C)")
    K = D["knots"]
    ch = ["T_out", "Tdewpoint", "RH_out", "Press_mm_hg", "Windspeed", "Visibility"]
    ax = S.ax(3.17, yt, 0.93, ht)
    for i, z in enumerate(ch):
        a, b = K[z]["at_hours"], K[z]["between"]
        ax.plot([b, a], [i, i], color=light(OPC["QUANT"], 0.45), lw=2.6, solid_capstyle="butt", zorder=2)
        ax.scatter(b, i, s=13, color=c, lw=0, zorder=4)
        ax.scatter(a, i, s=17, fc="white", ec=NAVY, lw=1.05, zorder=5, clip_on=False)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(5.55, -0.55)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_yticks(range(6), ["Temp.", "Dew pt.", "Humid.", "Press.", "Wind", "Visib."])
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("Multiples (%)", labelpad=0.5)
    S.head(2.68, HY, "b", "Rounding step")
    Q = {q["column"]: q["horizons"] for q in D["forecast"]}
    h = np.arange(1, 13) * 10
    best = lambda c, k: np.array([Q[c][str(z)]["best_" + k] for z in h])
    yb = 0.345
    hb = 0.70
    ax = S.ax(0.40, yb, 1.36, hb)
    d_, r_ = best("T_out", "published"), best("T_out", "measured")
    im = np.ones((1, 64, 4))
    im[..., :3] = to_rgb(BRICK)
    im[..., 3] = np.linspace(0.30, 0.05, 64)
    p = Polygon(np.r_[np.c_[h, d_], np.c_[h, r_][::-1]], closed=True, fc="none", ec="none")
    ax.add_patch(p)
    ax.imshow(im, extent=(h[0], h[-1], 0, r_.max()), aspect="auto", zorder=1).set_clip_path(p)
    glow(ax, h, r_, BRICK, lw=1.6, marker="o", ms=2.7, mec="white", mew=0.3)
    glow(ax, h, d_, NAVY, lw=1.6, marker="s", ms=2.5, mec="white", mew=0.3)
    ax.set_xlim(6, 122)
    ax.set_ylim(0, r_.max() * 1.34)
    ax.set_xticks([10, 60, 120])
    ax.set_xlabel("Horizon (min)", labelpad=0.5)
    ax.set_ylabel("MAE (°C)", labelpad=1)
    S.head(0.04, yb + hb + 0.075, "c", "Error at full hours")
    lab(ax, 9, r_.max() * 1.18, "measured inputs", BRICK, fontweight="semibold", va="center")
    lab(ax, 121, r_.max() * 0.10, "as published", NAVY, fontweight="semibold", ha="right", va="center")
    ch = ["T_out", "Tdewpoint", "RH_out", "Press_mm_hg", "Windspeed", "Visibility"]
    J = [0, 1, 2, 3, 4]
    Z = np.array([best(z, "measured")[J] / best(z, "published")[J] for z in ch])
    ax = S.ax(2.42, 0.20, 1.68, hb + 0.145)
    f = lambda v: np.clip(np.log2(v) / np.log2(40), 0, 1)
    for i in range(6):
        for j in range(5):
            tile(ax, j, i, SEQ(f(Z[i, j])))
            ax.text(j, i + 0.05, f"{Z[i,j]:.1f}", ha="center", va="center", fontsize=SMALL)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(5.5, -0.5)
    ax.set_yticks(range(6), ["Temp.", "Dew pt.", "Humid.", "Press.", "Wind", "Visib."])
    ax.set_xticks(range(5), ["10", "20", "30", "40", "50"])
    bare(ax)
    S.fig.text(2.385 / WID, 0.082 / H, "min", ha="right", va="baseline", fontsize=SMALL)
    S.head(1.92, yb + hb + 0.075, "d", "Error ratio")
    V = D["dev"]
    CO = [
        ("untreated", "No\nchain", STEEL),
        ("augmented", "Random\nchains", OCHRE),
        ("one", "Single\npass", OPC["GAP"]),
        ("peel", "PEEL\nhistory", BRICK),
        ("true", "True\nchain", SUB),
    ]
    rng = np.random.default_rng(0)
    for j, t_ in enumerate(dict.fromkeys(r["task"] for r in V)):
        ax = S.ax(4.90 + j * 0.75, 0.20, 0.69, H - 0.355 - 0.20)
        v = [r for r in V if r["task"] == t_]
        ax.axvspan(0, 1, color=PAPER, zorder=0)
        n_ = len(CO)
        for y_, (k_, l_, c_) in enumerate(CO):
            a = np.array([r[k_] for r in v])
            m = a.mean()
            lo_, hi_ = np.quantile(
                a[np.random.default_rng(1).integers(0, len(a), (10000, len(a)))].mean(1), [0.025, 0.975]
            )
            gbar(ax, 0, y_ - 0.42, m, 0.84, c_, a0=0.20)
            ax.scatter(
                a,
                y_ + 0.14 + 0.23 * (np.argsort(np.argsort(rng.random(len(a)))) / (len(a) - 1)),
                s=3.2,
                color=dark(c_, 0.6),
                lw=0,
                alpha=0.75,
                zorder=5,
            )
            ax.plot([lo_, hi_], [y_ + 0.02] * 2, color=INK, lw=1.25, zorder=7, solid_capstyle="butt")
            ax.text(0.035, y_ - 0.19, f"{100*m+1e-7:.1f}", va="center", fontsize=SMALL, zorder=8)
        ax.set_ylim(n_ - 0.5, -0.5)
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.5, 1], ["0", "50", "100"])
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.set_yticks(range(n_), [q[1] for q in CO] if j == 0 else [])
        ax.tick_params(axis="y", length=0, pad=2)
        ax.spines["left"].set_visible(False)
        ax.set_title(
            {"Bearing fault": "Bearing", "Accumulator state": "Accumul."}.get(t_, t_),
            fontsize=BASE,
            fontweight="semibold",
            pad=2,
            loc="left",
        )
        if j == 0:
            [l.set_linespacing(0.95) for l in ax.get_yticklabels()]
    S.head(4.24, HY, "e", "Accuracy on simulated devices (%)")
    return S.save("fig6_uses")


if __name__ == "__main__":
    setup()
    D = json.load(open(RES + "figure_data.json"))
    A = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}
    for k in [int(a) for a in sys.argv[1:]] or A:
        plt.close(A[k](D))
