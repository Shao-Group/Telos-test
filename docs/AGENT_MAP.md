# Agent map — Telos paper reproduction

A quick orientation for future agents. Read this first, then `HANDOFF.md` and `ARCHITECTURE.md`.
For the full ordered run sequence see `REPRODUCE.md`; for paper figure → file mapping see
[`figures/CATALOG.md`](../figures/CATALOG.md).

## Sibling checkouts

| Directory (siblings) | What it is |
|---|---|
| `Telos-test/` | Working copy of the paper-repro repo (this one). Has uncommitted docs/runner changes, local `runs/` and `plot_v2/` with real data. |
| `Telos-repro/` | Released paper-repro repo (same git history). **Mirror every figure change here.** No real `runs/` data; smoke-test with `--root ../Telos-test/runs/...`. |
| `Telos/` | Product package (`telos train/predict`). Never put paper extras here. |

Sync status (revision round 2): `grouped_aupr_bars.py`, `feature_window_plots.py`,
`thin_aupr_bars.py`, `assembler_palette.py` and `experiments/plot_pr_curves_from_predictions.py` are byte-identical in
both repos; copy them wholesale. `plot_experiments.py` and `configs/experiments.yaml`
differ only by Telos-test's pre-existing uncommitted `all_out`/`default_args` edits, so patch hunks
by hand rather than copying.

## Data flow

```text
FASTQ ─ workflow/Snakefile ─▶ bundles (BAM, assembly GTF, gffcompare TMAP)
      ─ src/experiments/*.py (via telos-repro run) ─▶ runs/<family>/<dt>__train_<a>__test_<b>/reports/benchmark_summary.csv
      ─ src/telos_repro/plotting/plot_experiments.py (via telos-repro plot) ─▶ plot_v2/<family>/...pdf
      ─ src/experiments/plot_pr_curves_from_predictions.py ─▶ fig03…fig13 (PR curves, main bars, Jaccard)
```

Registries: `configs/experiments.yaml` lists experiments (`module:`, `plot:`) and plots
(`plot_mode:` = the subcommand of `plot_experiments.py`). `telos_repro/runner.py` builds the argv
and rewrites `runs/...` to the configured `runs_root`.

## Plotting code (where figure changes go)

| File | Role |
|---|---|
| `plotting/plot_experiments.py` | CLI modes: `mouse`, `tissue`, `mouse-tissue`, `cross-annotation`, `novel-phase-a-cross`, `refseq-novel`, `feature-importance`, `window`, `all`. |
| `plotting/grouped_aupr_bars.py` | All baseline/RF/XGB AUPR bar figures. Key entry points are listed below. |
| `plotting/v1_style_labels.py` | The 18 canonical Human-Test datasets (3 PacBio, 3 cDNA, 3 dRNA, 9 SR), their order, accession labels, and the `stringtie`/`other` tool panels (`other` = IsoQuant on long reads, Scallop2 on SR). |
| `plotting/feature_window_plots.py` | Suppl. feature-importance and window-sweep figures. |
| `plotting/thin_aupr_bars.py` | Revised-manuscript AuPR bar figures (thin-bar style); reads `plot_v2/` TSVs. |
| `plotting/assembler_palette.py` | Assembler x model colors shared by PR curves and thin bars. |
| `experiments/plot_pr_curves_from_predictions.py` | Standalone main-text PR curves, `fig07/08/12` bars, `fig13` Jaccard. Not routed through `plot_experiments`. |

Entry points in `grouped_aupr_bars.py`:

- `draw_stacked_bar_panels`: the original layout (TSS/TES/Transcript rows, one tool panel).
- `plot_cross_annotation_per_dataset_bars` / `plot_novel_per_dataset_bars` write
  `aupr_bars_{stringtie,other}.pdf`, **plus `aupr_bars_combined.pdf`** (via
  `_draw_combined_tool_figure` → `draw_tool_paired_bar_panels`). That figure puts StringTie
  solid and IsoQuant/Scallop2 hatched side by side per dataset.
- `plot_benchmark_aupr_bars` (mouse/tissue, aggregated by data_type × assembler) and
  `plot_benchmark_aupr_bars_side_by_side` → `draw_side_by_side_bar_panels` (merged mouse | tissue).
- `LATEX_FONT_RC` + `_BOLD`: Computer Modern via matplotlib's bundled `cmr10`/`cmb10`, applied
  with `@plt.rc_context` on the bar drawers only. `cmr10` has no bold face, so bold text sets
  `fontfamily="cmb10"`. Avoid Unicode dashes in labels because the BaKoMa CM fonts lack them.
- Layout constants are module-level (`_SBS_*` for side-by-side, `_PAIR_*` for paired triplets).

Transcript AuPR from gtfcuff is in percent² units; it is divided by `TRANSCRIPT_PR_AUC_DIVISOR`
(10000).

## Paper ↔ figures

Revision round 2: the revised manuscript is built in `docs/paper/revised/` (`main.tex`, `suppl.tex`,
from `docs/paper/tools/make_revised_{main,suppl}.py`). Its bar figures come from
`plotting/thin_aupr_bars.py` (`plot_v2/manuscript_thin_bars/`), in the same assembler colors as the PR
curves (`plotting/assembler_palette.py`). Per-model figures (Jaccard, window sweep) use grey `#BBBBBB` /
orange `#E69F00` / blue `#0072B2`; feature importance uses Okabe-Ito. `plot_v2_mis/` is a superseded June
set whose IsoQuant transcript baselines predate the IsoQuant `cov` fix; the paper matches `plot_v2/`.
Fonts and legends are sized for a ~5.1 in printed width. Marked-up diffs: `python ../tools/make_diff.py main|suppl`
from `docs/paper/revised/` (table-aware latexdiff, title fix, "moved to Additional file 1" notes). The feature-extraction schematic is drawn by
`docs/paper/tools/make_feature_figure.py` (also writes an editable `.drawio`). The notes below
describe the earlier, pre-revision layout.

The paper is at `docs/paper/telos.tex` and `telos-suppl.tex`. The figure files they include are
mapped in `figures/CATALOG.md` ("Paper figure → output"). After the compact-layout change:

- Main: mouse + tissue → 1 figure; each StringTie/other pair (xanno, refseq-novel, aug-novel) → 1.
  That takes 8 figures down to 4.
- Suppl. cross-annotation: 10 → 5 (one `aupr_bars_combined.pdf` per pairing).
- The LaTeX captions still describe the old split figures ("upper panel StringTie…", panels a–c
  = TSS/TES/Transcript). Update them when swapping files in.
- `tss-bars`/`tes-bars`/`tr-bars` (from `plot_pr_curves_from_predictions`) still use the old
  upper/lower StringTie/other layout.

## Running locally

- Plotting only needs matplotlib/pandas. The base Anaconda `python` works with
  `PYTHONPATH=src python -m telos_repro.plotting.plot_experiments <mode> [--outdir DIR]`.
- Tests need the product package on the path:
  `PYTHONPATH=src:../Telos/src:../Telos python -m pytest -q`.
- No TeX and no PDF rasterizer on the lab box. To preview, monkeypatch `Figure.savefig` to also
  write a PNG and view that.
- `plot_v2/` and `runs/` are gitignored outputs. Running a plot mode overwrites its whole
  `plot_v2/<family>/` directory, so pass `--outdir` to a scratch directory for experiments.
