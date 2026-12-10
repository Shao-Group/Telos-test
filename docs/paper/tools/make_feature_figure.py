"""Redraw the feature-extraction schematic (main Fig. 13) with a colorblind-safe palette.

Geometry follows the original Lucidchart drawing (x in drawing units, TSS at 1030,
context window 361-1702 = 100 nt on each side). Colors avoid red/green pairs:
Okabe-Ito blue for the candidate TSS, sky blue for soft clips, amber/orange exons,
black start/end markers.

Usage: python make_feature_figure.py OUT.pdf [OUT.png OUT.svg ...] [OUT.drawio]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
from matplotlib.lines import Line2D

TSS_X, WIN = 1030, (361, 1702)
C = {
    "tss": "#0072B2",
    "cov_before": "#C6D3E1",
    "cov_after": "#6F8398",
    "window": "#F2F6FA",
    "window_edge": "#B8C4D0",
    "exon1": "#F6D776",
    "exon2": "#E69F00",
    "clip": "#56B4E9",
    "edge": "#3A3A3A",
    "intron": "#555555",
    "mark": "#111111",
    "text": "#222222",
}

COV = [  # (x0, x1, top) with baseline 490 (drawing units, y grows downward)
    (215, 329, 466), (332, 437, 443), (439, 449, 404), (453, 573, 360), (573, 779, 318),
    (780, 866, 360), (867, 882, 398), (883, 947, 426), (951, 975, 396), (976, 1028, 359),
    (1028, 1051, 359), (1054, 1070, 327), (1071, 1173, 357), (1173, 1215, 380),
    (1217, 1246, 402), (1247, 1279, 435), (1279, 1305, 404), (1306, 1369, 437),
    (1369, 1392, 400), (1393, 1400, 438), (1401, 1411, 446), (1412, 1607, 441),
    (1607, 1711, 462),
]

# y, exon1, exon2, strand, start-marker x (None if outside), clip, lead/tail line ends, end marker x
READS = [
    dict(y=610, e1=(536, 865), e2=(1058, 1387), s="+", start=512, tail=1555),
    dict(y=668, e1=(890, 1219), e2=(1411, 1740), s="+", start=908, clip=(829, 890), tail=1910),
    dict(y=727, e1=(451, 780), e2=(973, 1302), s="+", start=427, tail=1470),
    dict(y=786, e1=(540, 879), e2=(1071, 1400), s="+", start=555, clip=(488, 540), tail=1570),
    dict(y=838, e1=(846, 1176), e2=(1369, 1698), s="+", start=827, tail=1867),
    dict(y=892, e1=(215, 545), e2=(1283, 1612), s="+", lead=22, end=1626),
    dict(y=966, e1=(913, 1243), e2=(1623, 1952), s="+", start=932, clip=(852, 913), tail=2120),
    dict(y=1126, e1=(1871, 2201), e2=(438, 767), s="-", start=2226, tail=180),
    dict(y=1228, e1=(1805, 2134), e2=(330, 659), s="-", start=2158, tail=70),
]

H = 22  # exon height
Y = lambda y: -y  # flip to matplotlib coordinates


def arrow(ax, x0, x1, y, head=True):
    ax.annotate("", xy=(x1, Y(y)), xytext=(x0, Y(y)),
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=C["intron"],
                                lw=1.3, mutation_scale=11, shrinkA=0, shrinkB=0), zorder=2)


def exon(ax, x0, x1, y, color):
    ax.add_patch(FancyBboxPatch((x0, Y(y) - H / 2), x1 - x0, H,
                                boxstyle="round,pad=0,rounding_size=5",
                                fc=color, ec=C["edge"], lw=0.7, zorder=3))


def start_mark(ax, x, y):
    ax.plot([x], [Y(y)], "o", ms=9, mfc=C["mark"], mec="white", mew=1.2, zorder=5)


def end_mark(ax, x, y):
    ax.plot([x], [Y(y)], "^", ms=10, mfc=C["mark"], mec="white", mew=1.2, zorder=5)


def main(outs):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    ax.set_xlim(0, 2268)
    ax.set_ylim(-1640, -10)
    ax.set_aspect("auto")
    ax.axis("off")

    # context window
    ax.add_patch(Rectangle((WIN[0], Y(1252)), WIN[1] - WIN[0], 1252 - 540,
                           fc=C["window"], ec=C["window_edge"], lw=0.9, zorder=0))

    # coverage
    for x0, x1, top in COV:
        before = x1 <= TSS_X
        ax.add_patch(Rectangle((x0, Y(490)), x1 - x0, 490 - top,
                               fc=C["cov_before"] if before else C["cov_after"],
                               ec="white", lw=0.6, zorder=2))
    ax.plot([55, 1948], [Y(490)] * 2, color=C["edge"], lw=0.9, zorder=3)
    ax.text(690, Y(285), "Coverage before", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C["text"])
    ax.text(1395, Y(285), "Coverage after", ha="center", va="center",
            fontsize=13, fontweight="bold", color=C["text"])

    # candidate TSS
    ax.plot([TSS_X, TSS_X], [Y(245), Y(1365)], ls=(0, (6, 4)), color=C["tss"], lw=2.2, zorder=6)
    ax.annotate("", xy=(TSS_X, Y(245)), xytext=(TSS_X, Y(110)),
                arrowprops=dict(arrowstyle="-|>", color=C["tss"], lw=1.6, mutation_scale=16))
    ax.text(TSS_X, Y(62), "Candidate TSS", ha="center", va="center",
            fontsize=17, fontweight="bold", color=C["tss"])

    # reads
    for r in READS:
        y = r["y"]
        if r["s"] == "+":
            if "lead" in r:
                arrow(ax, r["lead"], r["e1"][0] - 2, y)
            arrow(ax, r["e1"][1], r["e2"][0] - 2, y)
            if "tail" in r:
                arrow(ax, r["e2"][1], r["tail"], y)
        else:
            arrow(ax, r["e1"][0], r["e2"][1] + 2, y)
            arrow(ax, r["e2"][0], r["tail"], y)
        if "clip" in r:
            exon(ax, *r["clip"], y, C["clip"])
        exon(ax, *r["e1"], y, C["exon1"])
        exon(ax, *r["e2"], y, C["exon2"])
        if r.get("start") is not None:
            start_mark(ax, r["start"], y)
        if "end" in r:
            end_mark(ax, r["end"], y)

    # 100-nt dimension brackets
    yb = Y(1330)
    for a, b in ((WIN[0], TSS_X), (TSS_X, WIN[1])):
        ax.annotate("", xy=(a + 4, yb), xytext=(b - 4, yb),
                    arrowprops=dict(arrowstyle="<|-|>", color=C["text"], lw=1.2,
                                    mutation_scale=12, shrinkA=0, shrinkB=0))
        ax.text((a + b) / 2, yb - 38, "100 nt", ha="center", va="center",
                fontsize=14, color=C["text"])
    for x in WIN:
        ax.plot([x, x], [Y(1252), yb - 18], color=C["window_edge"], lw=0.9, zorder=1)

    # legend: markers + feature counts
    yl = Y(1500)
    start_mark(ax, 150, 1500)
    ax.text(185, yl, "Read starts: 6", va="center", fontsize=13, color=C["text"])
    end_mark(ax, 640, 1500)
    ax.text(675, yl, "Read ends: 1", va="center", fontsize=13, color=C["text"])
    exon(ax, 1085, 1150, 1500, C["clip"])
    ax.text(1170, yl, "Soft clips: 3", va="center", fontsize=13, color=C["text"])
    ax.add_patch(Rectangle((1570, yl - 11), 30, 22, fc=C["cov_before"], ec="none"))
    ax.add_patch(Rectangle((1600, yl - 11), 30, 22, fc=C["cov_after"], ec="none"))
    ax.text(1650, yl, "Coverage", va="center", fontsize=13, color=C["text"])
    y2 = Y(1575)
    exon(ax, 150, 215, 1575, C["exon1"])
    ax.text(235, y2, "First exon", va="center", fontsize=12, color=C["text"])
    exon(ax, 640, 705, 1575, C["exon2"])
    ax.text(725, y2, "Second exon", va="center", fontsize=12, color=C["text"])
    ax.add_line(Line2D([1085, 1150], [y2, y2], color=C["tss"], lw=2.2, ls=(0, (6, 4))))
    ax.text(1170, y2, "Candidate TSS", va="center", fontsize=12, color=C["text"])
    ax.add_patch(Rectangle((1570, y2 - 11), 60, 22, fc=C["window"], ec=C["window_edge"]))
    ax.text(1650, y2, "Context window", va="center", fontsize=12, color=C["text"])

    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    for o in outs:
        fig.savefig(o, dpi=220)




def write_drawio(path, k=0.5):
    """Same figure as native diagrams.net shapes (editable in draw.io; importable into Lucidchart)."""
    from xml.sax.saxutils import quoteattr
    cells, n = [], [1]

    def cid():
        n[0] += 1
        return f"c{n[0]}"

    def box(x, y, w, h, style, value=""):
        cells.append(f'<mxCell id="{cid()}" value={quoteattr(value)} style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x*k:.1f}" y="{y*k:.1f}" width="{w*k:.1f}" height="{h*k:.1f}" as="geometry"/></mxCell>')

    def line(x0, y0, x1, y1, style):
        cells.append(f'<mxCell id="{cid()}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                     f'<mxPoint x="{x0*k:.1f}" y="{y0*k:.1f}" as="sourcePoint"/><mxPoint x="{x1*k:.1f}" y="{y1*k:.1f}" as="targetPoint"/>'
                     f'</mxGeometry></mxCell>')

    txt = lambda size, color=C["text"], bold=False, align="center": (
        f"text;html=1;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;fontFamily=Helvetica;"
        f"fontSize={size};fontColor={color};" + ("fontStyle=1;" if bold else ""))
    rect = lambda fc, ec="none", r=0: f"rounded={1 if r else 0};arcSize={r};whiteSpace=wrap;html=1;fillColor={fc};strokeColor={ec};"
    arr = lambda end="block", start="none", color=C["intron"], w=1.3, dash=0: (
        f"endArrow={end};startArrow={start};endFill=1;startFill=1;html=1;strokeColor={color};strokeWidth={w};"
        + ("dashed=1;dashPattern=6 4;" if dash else ""))
    exon_s = lambda fc: rect(fc, C["edge"], 25)
    start_s = f"ellipse;html=1;fillColor={C['mark']};strokeColor=#FFFFFF;strokeWidth=1.5;"
    end_s = f"triangle;direction=north;html=1;fillColor={C['mark']};strokeColor=#FFFFFF;strokeWidth=1.5;"

    box(WIN[0], 540, WIN[1] - WIN[0], 712, rect(C["window"], C["window_edge"]))
    for x0, x1, top in COV:
        box(x0, top, x1 - x0, 490 - top, rect(C["cov_before"] if x1 <= TSS_X else C["cov_after"], "#FFFFFF"))
    line(55, 490, 1948, 490, arr("none", color=C["edge"], w=1))
    box(490, 260, 400, 50, txt(13, bold=True), "Coverage before")
    box(1195, 260, 400, 50, txt(13, bold=True), "Coverage after")
    box(TSS_X - 250, 35, 500, 60, txt(18, C["tss"], True), "Candidate TSS")
    line(TSS_X, 110, TSS_X, 245, arr(color=C["tss"], w=2))
    line(TSS_X, 245, TSS_X, 1365, arr("none", color=C["tss"], w=2.5, dash=1))
    for r in READS:
        y, e1, e2 = r["y"], r["e1"], r["e2"]
        if r["s"] == "+":
            if "lead" in r:
                line(r["lead"], y, e1[0], y, arr())
            line(e1[1], y, e2[0], y, arr())
            if "tail" in r:
                line(e2[1], y, r["tail"], y, arr())
        else:
            line(e1[0], y, e2[1], y, arr())
            line(e2[0], y, r["tail"], y, arr())
        if "clip" in r:
            box(r["clip"][0], y - H / 2, r["clip"][1] - r["clip"][0], H, exon_s(C["clip"]))
        box(e1[0], y - H / 2, e1[1] - e1[0], H, exon_s(C["exon1"]))
        box(e2[0], y - H / 2, e2[1] - e2[0], H, exon_s(C["exon2"]))
        if r.get("start") is not None:
            box(r["start"] - 17, y - 17, 34, 34, start_s)
        if "end" in r:
            box(r["end"] - 18, y - 20, 36, 36, end_s)
    for a, b in ((WIN[0], TSS_X), (TSS_X, WIN[1])):
        line(a + 4, 1330, b - 4, 1330, arr("block", "block", C["text"], 1.2))
        box((a + b) / 2 - 100, 1345, 200, 50, txt(14), "100 nt")
    for x in WIN:
        line(x, 1252, x, 1350, arr("none", color=C["window_edge"], w=1))
    # legend
    box(133, 1483, 34, 34, start_s); box(185, 1475, 400, 50, txt(13, align="left"), "Read starts: 6")
    box(622, 1480, 36, 36, end_s); box(675, 1475, 400, 50, txt(13, align="left"), "Read ends: 1")
    box(1085, 1489, 65, 22, exon_s(C["clip"])); box(1170, 1475, 380, 50, txt(13, align="left"), "Soft clips: 3")
    box(1570, 1489, 30, 22, rect(C["cov_before"])); box(1600, 1489, 30, 22, rect(C["cov_after"]))
    box(1650, 1475, 300, 50, txt(13, align="left"), "Coverage")
    box(150, 1564, 65, 22, exon_s(C["exon1"])); box(235, 1550, 380, 50, txt(12, align="left"), "First exon")
    box(640, 1564, 65, 22, exon_s(C["exon2"])); box(725, 1550, 360, 50, txt(12, align="left"), "Second exon")
    line(1085, 1575, 1150, 1575, arr("none", color=C["tss"], w=2.5, dash=1))
    box(1170, 1550, 380, 50, txt(12, align="left"), "Candidate TSS")
    box(1570, 1564, 60, 22, rect(C["window"], C["window_edge"]))
    box(1650, 1550, 400, 50, txt(12, align="left"), "Context window")

    xml = ('<mxfile host="app.diagrams.net"><diagram id="feature" name="Feature extraction">'
           '<mxGraphModel dx="1200" dy="900" grid="0" gridSize="10" guides="1" tooltips="1" connect="0" arrows="1" '
           'fold="1" page="1" pageScale="1" pageWidth="1150" pageHeight="840" math="0" shadow="0"><root>'
           '<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
    open(path, "w").write(xml)


if __name__ == "__main__":
    outs = sys.argv[1:] or ["feature.pdf"]
    for o in outs:
        if o.endswith(".drawio"):
            write_drawio(o)
    main([o for o in outs if not o.endswith(".drawio")])
