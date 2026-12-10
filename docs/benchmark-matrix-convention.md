# Telos v2 benchmark matrix convention

This document defines the **fixed rules** for the `telos_v2 benchmark-matrix` command so runs stay reproducible and we do not re-derive them from memory.

## Purpose

Hand-written files like `src_v2/configs/benchmark.sr.refseq.train_SRR307903.yaml` repeat the same pattern: one **train** bundle (BAM, StringTie GTF, ref GTF, StringTie `.tmap`) and many **test** bundles. The **benchmark-matrix** subcommand generates that YAML from a small tuple of choices and can run `benchmark` immediately.

## CLI

From the repo root (with `PYTHONPATH=src_v2`):

```bash
python -m telos_v2.cli benchmark-matrix \
  --data-type sr \
  --train-annotation refseq \
  --test-annotation gencode \
  --outdir runs/benchmarks/example_cross_annot
```

- **`--bundles-root`** — override bundle tree (default: env `TELOS_BUNDLES_ROOT`, else first `data/bundles` found walking up from cwd and from the package).
- **`--stage1-config`** — override Stage I defaults (default: `src_v2/configs/stage1.defaults.yaml`).

## Parameters

### `data_type` (sequencing modality)

| Value     | Bundle folder under `data/bundles/<ref_id>/` |
|-----------|-----------------------------------------------|
| `sr`      | `sr/`                                         |
| `cdna`    | `ont_cdna/`                                   |
| `drna`    | `ont_drna/`                                   |
| `pacbio`  | `pacbio/`                                     |

### Train sample (fixed per `data_type`)

| `data_type` | Train sample directory name        |
|-------------|-------------------------------------|
| `sr`        | `SRR307903`                         |
| `cdna`      | `ENCFF023EXJ`                       |
| `drna`      | `NA12878-DirectRNA_All_Guppy_4.2.2` |
| `pacbio`    | `ENCFF450VAU`                       |

These names are the **directory names** under the modality folder (same as in `run_all_fastq_bundles` / `bundle_manifest.yaml` layout).

### `train_annotation` / `test_annotation`

Each selects a **ref bundle id** (folder under `data/bundles/`):

| Annotation | `ref_id`              |
|------------|------------------------|
| `refseq`   | `GRCh38_refseq_p14`    |
| `gencode`  | `GRCh38_gencode49`     |
| `ensembl`  | `GRCh38_ensembl115`    |

- **Train** uses the fixed train sample under **`train_annotation`** + **`data_type`** modality. The train manifest is read **StringTie-only** (`assembler_id: stringtie`): `alignments.sorted_bam`, `ref_annotation_gtf`, `gffcompare.tmap`.
- **Tests** are **all other samples** under **`test_annotation`** + the **same** modality with `bundle_manifest.yaml`, **excluding** the fixed train sample id. Each such sample expands to **one benchmark row per assembler** that has `gffcompare.tmap` (typically **stringtie** + **isoquant** on long-read bundles, **stringtie** + **scallop2** on short-read). Row **`id`** is `<sample_id>__<assembler_id>` (e.g. `ENCFF370NFS__isoquant`); **`assembler_id`**, **`gtf`**, and **`tmap`** are per-assembler; **`bam`** and **`ref_gtf`** are shared for that sample.

## Generated `generated_benchmark.yaml` contents

- **`schema_version`**: `2` — includes fields required for legacy-style transcript PR (below).
- **`train`**: `bam`, `gtf`, `ref_gtf`, `tmap`, `config` (stage1 mapping YAML), optional `outdir` (`<outdir>/train/`).
- **`tests[]`**: for each non-train sample × each manifest assembly with `gffcompare.tmap`: `id` (`<sample>__<assembler_id>`), **`assembler_id`**, `bam`, `gtf`, **`ref_gtf`**, **`tmap`**, **`config`**. `ref_gtf` is required when `analysis.pr_vs_baseline.enabled` is true so `benchmark` can run `gffcompare -r ref_gtf` (after chrom filtering) after `gtfformat update-transcript-cov`.
- **`analysis.pr_vs_baseline`**: `measure` is passed to `gtfcuff roc` (default `cov`). **`filter_validation_chroms`** (default `true`) runs `gtfformat filter-chrom` on **both** the test **assembly GTF** and **`ref_gtf`**, restricting each to **validation chromosomes** only (same autosome train/val split as Stage I/II: `stage1.training.split_policy` in the shared stage1 config). The filtered reference is what `gffcompare -r` uses, so comparison is against the annotation on validation chroms only—not the full genome GTF. If no validation seqnames are inferred for a file, that file may be left unfiltered (see `transcript_pr_pipeline._apply_pr_chrom_filter`). Optional **`chromosomes_file`** is a single text file (one seqname per line) applied to **both** GTFs, matching legacy `validation_chromosomes.txt`. **`save_pr_tables`**: when `true`, write extra curve/summary files under each test’s `reports/pr/`. Optional `gffcompare_bin` / `gtfcuff_bin`.
- **`analysis.enabled`** with **`pr_vs_baseline: true`**: sklearn metrics merged with the **bundle** tmap (`aupr_rf`, etc.) are **not** computed, because they disagree with the legacy gffcompare+gtfcuff procedure. Set `pr_vs_baseline: false` if you want only the fast sklearn×tmap columns.

The file begins with comment lines explaining the PR pipeline and optional overrides.

## Generated layout

- `outdir/reports/generated_benchmark.yaml` — full benchmark config (with header comments).
- `train.outdir` in YAML is set to `outdir/train/` so training artifacts stay under the benchmark run.
- Standard `benchmark` behavior: per-test predicts under `outdir/tests/<id>/` (id includes `__assembler` for matrix-generated configs).

## Changing the matrix

Update **`src_v2/telos_v2/benchmark_matrix.py`** (`ANNOTATION_TO_REF_ID`, `DATA_TYPE_TO_MODALITY`, `TRAIN_SAMPLE_BY_DATA_TYPE`) and keep this doc in sync.
