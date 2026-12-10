# Telos paper reproduction

This repository rebuilds the datasets, numeric results, and figures for the Telos
manuscript. Product training and prediction come from a pinned checkout of **Telos**;
this repository owns paper-specific orchestration, evaluation, plotting, and the
FASTQ-to-bundle workflow.

```text
public FASTQ + reference releases
  → Snakemake bundles (BAM, assembly GTF, gffcompare TMAP)
  → Telos train/predict through telos-repro experiment runners
  → runs/* machine-readable reports
  → plot_v2/* figures
```

## Start here

Build the alignment and assembly bundles with the Snakemake workflow
([workflow/README.md](workflow/README.md)), then run the experiments and figures with
`telos-repro run` and `telos-repro plot` as described below. The exact commands used in the
paper are also listed in Additional file 1 (Supplementary Note 6) of the manuscript.

## Requirements

| Requirement | Purpose |
|---|---|
| Python 3.12 environment from `environment.yml` | Telos experiments and plotting |
| Compatible pinned Telos checkout | Product `train` and `predict` implementation |
| Snakemake with Conda support | FASTQ-to-bundle workflow |
| SRA Toolkit | SRA downloads |
| gffcompare | bundle labels and transcript PR evaluation |
| Large multicore machine or scheduler | full alignment, assembly, and benchmark grid |

The workflow pins its bioinformatics tools in `workflow/envs/`. Record the exact
Telos and Telos-repro commits and the resolved Conda environment for every release run.

## Minimal installation check

Assuming sibling clones named `Telos-repro` and `Telos`:

```bash
cd Telos-repro
conda env create -f environment.yml
conda activate telos-repro
conda install -c conda-forge -c bioconda \
  snakemake-minimal sra-tools gffcompare=0.12.10 ncbi-datasets-cli
python -m pip install -e ../Telos
python -m pip install -e .

cp configs/paths.example.yaml configs/paths.yaml
telos-repro list -v
pytest -q
```

`configs/paths.yaml` is ignored by Git. Relative values resolve from the repository
root; absolute values allow large bundle, run, cache, and figure trees to live on a
separate disk.

## Result families

| Output | Expected scope |
|---|---:|
| `runs/cross_annotation_repro` | 28 benchmark summaries |
| `runs/cross-anno-refseq` | 4 RefSeq→GENCODE summaries |
| `runs/novel_ref_all` | 66 augmented refs, 44 GENCODE TMAP rows |
| `runs/novel_phase_a_cross_annotation` | 4 summaries |
| `runs/mouse_cross_species_gencode` | 4 summaries |
| `runs/tissue_human_gencode` | 4 summaries |
| `runs/human_gencode_feature_window` | 32 summaries |
| `runs/stage1_feature_importance_gencode` | built-in and permutation reports |
| `runs/refseq_novel_eval` | site and transcript reports |

The 28-cell matrix is four modalities multiplied by seven annotation pairs:
GENCODE→GENCODE and all six directions where the training and test annotations differ.
RefSeq→RefSeq and Ensembl→Ensembl are not part of the retained result scope.

## Experiment interface

```bash
telos-repro list -v
telos-repro status -v
telos-repro run -n <experiment-id> -- <experiment arguments>
telos-repro run <experiment-id> -- <experiment arguments>
```

Arguments after `--` are forwarded to the experiment. Use `-n` before the experiment ID to inspect
the resolved command without running it. Train/predict calls go through
`telos_repro.backend` to the product `telos` package; paper-only logic remains here.

## Figures

No single registered target currently covers the main PR/Jaccard driver and Novel
Phase A in addition to the standard plots. Regenerate every figure family with:

```bash
telos-repro plot all
telos-repro plot novel_phase_a_cross

python -m experiments.plot_pr_curves_from_predictions \
  --root runs/cross_annotation_repro \
  --outdir plot_v2/cross_annotation_repro \
  --train-annotation gencode \
  --test-annotation gencode \
  --subset all \
  --recompute-jaccard
```

Configured `runs_root` and `figures_root` are honored by registered run/plot commands.
Pass explicit absolute roots to the standalone PR/Jaccard driver when using another disk.
Figure-driving data include `benchmark_summary.csv`, RefSeq-novel TSV reports, and
feature-importance TSV/JSON reports; they are not all named `benchmark_summary.csv`.

See [figures/CATALOG.md](figures/CATALOG.md) for the output catalog.

## Repository boundaries

| Layer | Responsibility |
|---|---|
| Product Telos | train, predict, features, labels, and model artifacts |
| This repository | bundle matrices, paper evaluations, experiments, and plots |

Paper-only code lives under `src/telos_repro/` and `src/experiments/`. It should not be
merged into the product Telos repository unless explicitly requested. Machine-local
paths belong only in ignored configuration files.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
