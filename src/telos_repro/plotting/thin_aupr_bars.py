"""Manuscript AuPR bar figures in the thin-triplet style.

Six thin bars per dataset: baseline / Telos-RF / Telos-XGB for StringTie (blue) and
IsoQuant or Scallop2 (orange), in the same assembler x model shades as the PR curves
(``assembler_palette``). Baselines are hatched (the dotted line of the PR curves).
Figures are drawn near their printed width so fonts and the legend stay readable.

Reads the per-dataset TSVs that ``plot_experiments`` writes under ``plot_v2/``:

  PYTHONPATH=src python -m telos_repro.plotting.thin_aupr_bars [--plot-root plot_v2] [--outdir plot_v2/manuscript_thin_bars]

Outputs (PDF + PNG):
  main_mouse_tissue, main_xanno_gencode_to_refseq, main_novel_refseq_and_augmented,
  suppl_xanno_<train>_to_<test> for the other cross-annotation pairings (incl. gencode_to_gencode).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from telos_repro.plotting.assembler_palette import model_color
from telos_repro.plotting.grouped_aupr_bars import (
    LATEX_FONT_RC,
    MOUSE_DATASET_ACCESSIONS,
    TISSUE_DATASET_ACCESSIONS,
    _decorate_panel_groups,
    _paired_tool_frame,
)

# (baseline, Telos-RF, Telos-XGB) per assembler group, as in the PR curves
SHADES = {sfx: tuple(model_color(asm, m) for m in ("baseline", "rf", "xgb"))
          for sfx, asm in (("st", "stringtie"), ("ot", "isoquant"))}
NAME = {"st": "StringTie", "ot": "IsoQuant / Scallop2"}
MODEL_LABELS = ("Baseline", "Telos-RF", "Telos-XGB")
BOLD = {"fontfamily": "cmb10"}

BW, IN, GAP = 0.105, 0.012, 0.06  # bar width, gap within a triplet, gap between assemblers
FIG_W = 8.0  # inches; printed at ~5.1 in, so fonts print at ~0.64x
PANEL_H = 1.55
F_LEGEND, F_XTICK, F_YTICK, F_ROW, F_GROUP, F_TITLE = 14, 11, 10.5, 13, 12, 13

LAB = ("TSS", "TES", "Transcript")
CORE = ("stage1_tss", "stage1_tes", "transcript_pr")
NOVEL = ("sites_tss", "sites_tes", "transcript_novel_pr")
ANN = {"gencode": "GENCODE", "refseq": "RefSeq", "ensembl": "Ensembl"}
DT_NAME = {"pacbio": "PacBio", "cdna": "cDNA", "drna": "dRNA", "sr": "Short Reads"}
SUPPL_PAIRS = (("gencode", "gencode"), ("gencode", "ensembl"), ("ensembl", "gencode"),
               ("ensembl", "refseq"), ("refseq", "gencode"), ("refseq", "ensembl"))


def _vals(fr: pd.DataFrame, sfx: str) -> list[np.ndarray]:
    return [fr[f"{m}_{sfx}"].to_numpy(float) for m in ("baseline", "rf", "xgb")]


def draw_thin(ax: plt.Axes, x: np.ndarray, fr: pd.DataFrame) -> None:
    span = 3 * BW + 2 * IN
    for k, sfx in enumerate(("st", "ot")):
        c0 = x + (-1 if k == 0 else 1) * (span / 2 + GAP / 2)
        for j, (v, col) in enumerate(zip(_vals(fr, sfx), SHADES[sfx])):
            kw = dict(hatch="////", edgecolor="white", lw=0) if j == 0 else dict(lw=0)
            ax.bar(c0 + (j - 1) * (BW + IN), v, BW, color=col, zorder=2, **kw)


def legend_thin(fig: plt.Figure, y: float = 1.0) -> None:
    """Two rows (StringTie / IsoQuant-Scallop2) x three models; row names as label-only entries."""
    blank = lambda lbl: Patch(visible=False, label=lbl)
    hs = {s: [Patch(facecolor=SHADES[s][0], edgecolor="white", hatch="////", lw=0, label=MODEL_LABELS[0]),
              Patch(color=SHADES[s][1], label=MODEL_LABELS[1]), Patch(color=SHADES[s][2], label=MODEL_LABELS[2])]
          for s in ("st", "ot")}
    handles = [blank(NAME["st"] + ":"), blank(NAME["ot"] + ":")]  # column-major fill with ncol=4
    for j in range(3):
        handles += [hs["st"][j], hs["ot"][j]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=4, fontsize=F_LEGEND,
               frameon=True, columnspacing=1.4, handlelength=1.6, handletextpad=0.5, borderaxespad=0.2)


def _frame(plot_root: Path, d: str, stem: str) -> pd.DataFrame:
    rd = lambda p: pd.read_csv(plot_root / d / f"aupr_per_dataset_{stem}__{p}.tsv", sep="\t")
    return _paired_tool_frame(rd("stringtie"), rd("other"))


def _save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


STRIP_FC = "#e8e8e8"  # header strip above a block of panels (facet-strip style)


def _strip(fig: plt.Figure, ax: plt.Axes, y0_in: float, h_in: float, text: str) -> None:
    """Shaded full-width header strip with a bold left-aligned label; y in inches from the bottom."""
    from matplotlib.patches import Rectangle

    H = fig.get_size_inches()[1]
    pos = ax.get_position()
    fig.patches.append(Rectangle((pos.x0, y0_in / H), pos.width, h_in / H, transform=fig.transFigure,
                                 facecolor=STRIP_FC, edgecolor="none", zorder=0))
    fig.text(pos.x0 + 0.08 / fig.get_size_inches()[0], (y0_in + h_in / 2) / H, text, ha="left", va="center",
             fontsize=F_TITLE, **BOLD)


@plt.rc_context(LATEX_FONT_RC)
def fig_rows(rows: list[tuple[str, pd.DataFrame]], out: Path, headers: dict[int, str] | None = None,
             panel_h: float = PANEL_H) -> None:
    """Stacked metric panels. ``headers`` maps the first row index of a block to its header-strip text;
    each block repeats the sequencing-platform labels above its first panel."""
    plt.rcParams["hatch.linewidth"] = 0.35
    headers = headers or {}
    n = len(rows)
    ax_h, gap = panel_h * 0.80, 0.14          # panel height, gap between panels (in)
    strip_h, grp_h, blk_gap = 0.27, 0.24, 0.22  # header strip, platform labels, extra gap before a block
    bottom, legend_h = 1.0, 0.62                # x tick labels; legend band
    starts = sorted(set(headers) | {0})
    heights = []  # (axes bottom) computed top-down
    y = 0.0
    for i in range(n):
        if i in starts:
            y += (blk_gap if i else 0) + (strip_h if i in headers else 0) + grp_h
        elif i:
            y += gap
        y += ax_h
        heights.append(y)
    H = bottom + y + legend_h
    fig = plt.figure(figsize=(FIG_W, H))
    L, R = 0.115, 0.995
    axes = []
    for i, (lab, fr) in enumerate(rows):
        ax = fig.add_axes((L, (H - legend_h - heights[i]) / H, R - L, ax_h / H), sharex=axes[0] if axes else None)
        axes.append(ax)
        x = np.arange(len(fr), dtype=float)
        draw_thin(ax, x, fr)
        _decorate_panel_groups(ax, fr, x, draw_group_titles=(i in starts), sr_shift=False, fontsize=F_GROUP)
        v = fr.filter(regex="_(st|ot)$").to_numpy(float)
        ax.set_ylim(0, np.nanmax(v) * 1.08)
        ax.set_xlim(-0.6, len(fr) - 0.4)
        ax.grid(axis="y", ls=":", alpha=0.4)
        ax.tick_params(labelsize=F_YTICK)
        ax.set_ylabel(lab, fontsize=F_ROW, **BOLD)
        if i < n - 1:
            ax.tick_params(axis="x", labelbottom=False)
        if i in headers:
            top_in = H - legend_h - heights[i] + ax_h + grp_h
            _strip(fig, ax, top_in, strip_h, headers[i])
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(rows[-1][1]["dataset_label"], rotation=45, ha="right", fontsize=F_XTICK)
    fig.text(0.012, (bottom + y / 2) / H, "AuPR", rotation=90, ha="center", va="center", fontsize=F_ROW)
    legend_thin(fig, y=(H - legend_h + 0.08) / H)
    _save(fig, out)


def _agg_frame(plot_root: Path, d: str, stem: str) -> pd.DataFrame:
    t = pd.read_csv(plot_root / d / f"aupr_agg_{stem}.tsv", sep="\t")
    out = []
    for dt in ("pacbio", "cdna", "drna", "sr"):
        s = t[t.data_type == dt]
        st = s[s.assembler_id == "stringtie"].iloc[0]
        ot = s[s.assembler_id != "stringtie"].iloc[0]
        out.append({"dt": dt, **{f"{m}_st": st[m] for m in ("baseline", "rf", "xgb")},
                    **{f"{m}_ot": ot[m] for m in ("baseline", "rf", "xgb")}})
    return pd.DataFrame(out)


@plt.rc_context(LATEX_FONT_RC)
def fig_mouse_tissue(plot_root: Path, out: Path) -> None:
    plt.rcParams["hatch.linewidth"] = 0.35
    fig, axes = plt.subplots(3, 2, figsize=(FIG_W, 5.3))
    cols = (("(a) Mouse-Test", "mouse_cross_species_gencode", MOUSE_DATASET_ACCESSIONS),
            ("(b) Tissue-Test", "tissue_human_gencode", TISSUE_DATASET_ACCESSIONS))
    for c, (title, d, acc) in enumerate(cols):
        for r, (lab, stem) in enumerate(zip(LAB, CORE)):
            ax = axes[r][c]
            fr = _agg_frame(plot_root, d, stem)
            x = np.arange(4, dtype=float)
            draw_thin(ax, x, fr)
            ax.set_ylim(0, np.nanmax(fr.filter(regex="_(st|ot)$").to_numpy(float)) * 1.1)
            ax.set_xlim(-0.6, 3.6)
            ax.grid(axis="y", ls=":", alpha=0.4)
            ax.tick_params(labelsize=F_YTICK)
            ax.set_xticks(x)
            ax.set_xticklabels([DT_NAME[t] for t in fr.dt] if r == 2 else [], fontsize=F_XTICK)  # accessions: caption
            if c == 0:
                ax.set_ylabel(lab, fontsize=F_ROW, **BOLD)
            if r == 0:
                ax.set_title(title, fontsize=F_TITLE, **BOLD)
    fig.supylabel("AuPR", fontsize=F_ROW, x=0.0)
    fig.subplots_adjust(left=0.125, right=0.995, top=0.95, bottom=0.05, hspace=0.14, wspace=0.17)
    legend_thin(fig, y=axes[0][0].get_position().y1 + 0.35 / fig.get_size_inches()[1])
    _save(fig, out)


def _pair_header(train: str, test: str) -> str:
    return f"Training annotation: {ANN[train]};  evaluation annotation: {ANN[test]}"


def run(plot_root: Path, outdir: Path) -> None:
    x = "cross_annotation_repro"
    fig_mouse_tissue(plot_root, outdir / "main_mouse_tissue")
    fig_rows([(l, _frame(plot_root, f"{x}/gencode__to__refseq", s)) for l, s in zip(LAB, CORE)],
             outdir / "main_xanno_gencode_to_refseq", headers={0: _pair_header("gencode", "refseq")})
    rows = [(l, _frame(plot_root, "refseq_novel_eval/gencode", s)) for l, s in zip(LAB, NOVEL)] + \
           [(l, _frame(plot_root, "novel_phase_a_cross_annotation/gencode__to__gencode", s)) for l, s in zip(LAB, CORE)]
    fig_rows(rows, outdir / "main_novel_refseq_and_augmented",
             headers={0: "(a) RefSeq-novel: sites and transcripts absent from RefSeq",
                      3: "(b) Augmented GENCODE: novel sites and transcripts supported by both assemblers"},
             panel_h=1.22)
    for a, b in SUPPL_PAIRS:
        fig_rows([(l, _frame(plot_root, f"{x}/{a}__to__{b}", s)) for l, s in zip(LAB, CORE)],
                 outdir / f"suppl_xanno_{a}_to_{b}",
                 headers={0: _pair_header(a, b)})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plot-root", type=Path, default=Path("plot_v2"))
    p.add_argument("--outdir", type=Path, default=Path("plot_v2/manuscript_thin_bars"))
    a = p.parse_args(argv)
    run(a.plot_root, a.outdir)
    print(f"[telos_repro] thin AuPR bars -> {a.outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
