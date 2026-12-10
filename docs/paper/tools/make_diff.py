"""Build the marked-up diff of the revised manuscript or supplement (table-aware latexdiff).

Tables are treated as picture environments, so a deleted or moved table is handled as one block
instead of being flattened into struck-out text. Afterwards this script repairs the title line
(latexdiff cannot mark up the optional argument of \\title), shows each deleted table in red with a
cross over it (latexdiff would otherwise comment it out), and adds a visible note where a float was
moved to Additional file 1.

Usage (from docs/paper/revised, with latexdiff on PATH):
  python ../tools/make_diff.py main      # main-old.tex + main.tex -> main-diff.tex
  python ../tools/make_diff.py suppl     # suppl-old.tex + suppl.tex -> suppl-diff.tex
"""
import re
import subprocess
import sys
from pathlib import Path

PICTUREENV = r"(?:picture|DIFnomarkup|table|tabular|longtable)[\w\d*@]*"

# Moved floats in the main text: anchor (the graphics file or the text right after the float) -> note
MAIN_NOTES = {
    "tss-bars.pdf": "Figure merged into Additional file~1: Fig.~S1.",
    "tes-bars.pdf": "Figure merged into Additional file~1: Fig.~S1.",
    "tr-bars.pdf": "Figure merged into Additional file~1: Fig.~S1.",
    r"\DIFdelend The \textit{Human-Test} category": "Table~1 (datasets) moved to Additional file~1: Table~S1.",
    # Overleaf version keeps a commented-out copy of the table, which then follows the deletion
    (r"\DIFdelend \subsection{Stage II:", r"\DIFdelend %DIF >  \begin{table}[!t]"):
        "Table~2 (hyperparameters) moved to Additional file~1: Table~S3.",
}


def note(text: str) -> str:
    return "\\DIFaddbegin \\DIFadd{[" + text + "]}\\DIFaddend \n\n"


def run_latexdiff(old: Path, new: Path) -> str:
    cmd = ["latexdiff", "--type=UNDERLINE", "--graphics-markup=both", "--math-markup=whole",
           f"--config=PICTUREENV={PICTUREENV}", str(old), str(new)]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def fix_title(diff: str, old: str, new: str) -> str:
    get = lambda s: re.search(r"\\title\[([^\]]*)\]\{([^}]*)\}", s)
    o, n = get(old), get(new)
    if not (o and n) or o.group(2) == n.group(2):
        return diff
    lines = diff.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("\\DIFdelbegin %DIFDELCMD < \\title["))
    j = next(k for k in range(i, len(lines)) if "\\title[" in lines[k] and "DIFaddbegin" in lines[k])
    lines[i:j + 1] = [f"\\title[{n.group(1)}]{{\\DIFdel{{{o.group(2)}}} \\DIFadd{{{n.group(2)}}}}}", ""]
    return "\n".join(lines)


CROSS_PREAMBLE = r"""
\usepackage{tikz} %DIF PREAMBLE
\newsavebox{\DIFtabbox} %DIF PREAMBLE
\newcommand{\DIFcrossbox}{\ifdim\dimexpr\ht\DIFtabbox+\dp\DIFtabbox\relax>0.62\textheight\sbox{\DIFtabbox}{\resizebox*{!}{0.62\textheight}{\usebox{\DIFtabbox}}}\fi\ifdim\wd\DIFtabbox>\linewidth\sbox{\DIFtabbox}{\resizebox{\linewidth}{!}{\usebox{\DIFtabbox}}}\fi\begin{tikzpicture}\node[inner sep=1pt](b){\usebox{\DIFtabbox}};\draw[red,thick](b.south west)--(b.north east)(b.north west)--(b.south east);\end{tikzpicture}} %DIF PREAMBLE
"""


def show_deleted_tables(diff: str) -> str:
    """Re-insert each commented-out deleted table, red and crossed out, after its commented copy."""
    lines = diff.split("\n")
    out, k, n = [], 0, 0
    while k < len(lines):
        line = lines[k]
        out.append(line)
        if "%DIFDELCMD < \\begin{table}" in line:
            body = []
            while True:
                m = re.search(r"%DIFDELCMD < (.*)$", lines[k])
                body.append(m.group(1) if m else lines[k])
                if "%DIFDELCMD < \\end{table}" in lines[k]:
                    break
                k += 1
                out.append(lines[k])
            text = "\n".join(b for b in body[1:-1] if not b.lstrip().startswith(("\\label", "\\centering")))
            text = re.sub(r"\\label\{[^}]*\}", "", text)
            cap = ""
            i = text.find("\\caption{")
            if i >= 0:
                j, depth = i + len("\\caption{"), 1
                while depth:
                    depth += {"{": 1, "}": -1}.get(text[j], 0)
                    j += 1
                # sn-jnl prints a table caption from inside tabular, so set it by hand
                cap = ("\\refstepcounter{table}{\\small\\color{red}\\textbf{Table~\\thetable}\\enspace "
                       + text[i + 9:j - 1] + "\\par}\\smallskip")
                text = text[:i] + text[j:]
            text = "\n".join(l for l in text.split("\n") if l.strip())  # no paragraph breaks inside the box
            # the box is built before the float: sn-jnl redefines tabular inside table environments
            out += ["\\begin{lrbox}{\\DIFtabbox}\\color{red}", text, "\\end{lrbox}%",
                    re.sub(r"\\begin\{table\}(\[[^]]*\])?", r"\\begin{table}[!htbp]", body[0]), "\\centering", cap, "\\DIFcrossbox", body[-1]]
            n += 1
        k += 1
    diff = "\n".join(out)
    if n:
        diff = diff.replace("%DIF PREAMBLE EXTENSION ADDED BY LATEXDIFF", CROSS_PREAMBLE.strip() + "\n%DIF PREAMBLE EXTENSION ADDED BY LATEXDIFF", 1)
    return diff


def add_notes(diff: str, notes: dict[str, str]) -> str:
    lines = diff.split("\n")
    for anchors, text in notes.items():
        anchors = anchors if isinstance(anchors, tuple) else (anchors,)  # alternatives: first with one match wins
        for anchor in anchors:
            hits = [k for k, l in enumerate(lines) if anchor in l and not l.lstrip().startswith("%")]  # skip commented-out copies
            if len(hits) == 1:
                break
        else:
            raise SystemExit(f"note anchor {anchors!r}: no alternative matches exactly once")
        k = hits[0]
        if anchor.endswith(".pdf"):  # deleted figure: note after the \DIFdelend that closes it
            k = next(m for m in range(k, len(lines)) if lines[m].startswith("\\DIFdelend"))
            lines[k] = lines[k].replace("\\DIFdelend", "\\DIFdelend " + note(text), 1)
        else:
            lines[k] = lines[k].replace("\\DIFdelend", "\\DIFdelend " + note(text), 1)
    return "\n".join(lines)


def main(which: str) -> None:
    old, new = Path(f"{which}-old.tex"), Path(f"{which}.tex")
    diff = run_latexdiff(old, new)
    diff = fix_title(diff, old.read_text(), new.read_text())
    diff = show_deleted_tables(diff)
    # shrink replaced figures so old + new images fit on one page and stay near their text
    diff = diff.replace("\\providecommand{\\DIFscaledelfig}{0.5}", "\\providecommand{\\DIFscaledelfig}{0.3}", 1)
    # marked-up captions are longer; a figure restricted to [t] can then block every later float
    diff = re.sub(r"\\begin\{figure\}(\[[^\]]*\])?", r"\\begin{figure}[!htbp]", diff)
    if which == "suppl":
        # full-page supplementary figures plus their shrunk old version overflow the page and push the
        # caption off it; cap the height (only shrinks figures taller than this)
        diff = re.sub(r"\\includegraphics\[width=([^\]]*)\]", r"\\includegraphics[width=\1,height=0.55\\textheight,keepaspectratio]", diff)
    if which == "main":
        diff = add_notes(diff, MAIN_NOTES)
    Path(f"{which}-diff.tex").write_text(diff)
    print(f"wrote {which}-diff.tex")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
