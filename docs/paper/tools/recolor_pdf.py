"""Recolor fill/stroke RGB operators in a vector PDF (colorblind-safe versions of feature.pdf and jaccard.pdf).
Usage: python recolor_pdf.py in.pdf out.pdf feature|jaccard   (needs pikepdf)"""
import sys, re, pikepdf
MAPS = {
    # feature.pdf: red read-start/end markers -> black; green soft-clip/window boxes -> light blue; green shaded window -> grey
    "feature": {b".9098 .07450 .07450": b"0 0 0", b".8862 .09019 .09019": b"0 0 0",
                b".7647 .9686 .7843": b".6510 .8078 .8902", b".3294 .7686 .3686": b".6 .6 .6"},
    # jaccard.pdf: blue/orange/green -> grey/orange/blue (Okabe-Ito)
    "jaccard": {b"0.1215686275 0.4666666667 0.7058823529": b"0.7333 0.7333 0.7333",
                b"1 0.4980392157 0.0549019608": b"0.9020 0.6235 0",
                b"0.1725490196 0.6274509804 0.1725490196": b"0 0.4471 0.6980"},
}
MAPS["window"] = MAPS["jaccard"]  # matplotlib default blue/orange/green lines
src, dst, kind = sys.argv[1:4]
pdf = pikepdf.open(src)
def fix(stream):
    data = stream.read_bytes()
    for a, b in MAPS[kind].items():
        pat = rb"\s+".join(re.escape(x) for x in a.split())
        data = re.sub(pat + rb"(?=\s+(?:rg|RG|sc|SC|scn|SCN)\b)", b, data)
    stream.write(data)
for pg in pdf.pages:
    c = pg.Contents
    for s in (c if isinstance(c, pikepdf.Array) else [c]):
        fix(s)
    for _, xo in (pg.Resources.get("/XObject") or {}).items():
        if xo.get("/Subtype") == "/Form":
            fix(xo)
pdf.save(dst)
