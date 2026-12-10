# Telos + RNA-seq pipeline — handoff notes

This document summarizes repository context, design decisions, and tooling so work can continue in a new session without re-deriving context.

---

## 1. What Telos is

**Telos** filters **boundary sites (TSS/TES)** from **assembler GTF output** (e.g. StringTie, IsoQuant, Scallop). It uses:

- **Sorted BAM** (alignments; coverage, soft clips, splice signals via **rnaseqtools**)
- **Assembler GTF** (transcript models to score)
- **Reference annotation GTF** (labels / evaluation)
- **GFFCompare `.tmap`** (mapping assembler features to reference)

Orchestration today: `install.py` writes `project_config/<prefix>_config.pkl`; `train_all_data.py` / `test_all.py` shell out to `extract_features.py`, `label_candidates.py`, `train_model.py` / `validate_with_pretrained.py`, `generate_roc_data.py`.

---

## 2. Planned architecture (from earlier design discussion)

Three conceptual layers:

1. **Data generation** — FASTQ → align → assembler GTFs → **GFFCompare** → BAM + GTF + ref GTF + **tmap** (+ manifest).
2. **Telos train** — features → labels → train models → ROC/metrics.
3. **Telos test** — same feature path + **pretrained** models + selected feature lists from a training run.

**YAML schemas** (machine-readable contracts):

- `schemas/telos_data_and_experiment.schema.yaml` — JSON Schema 2020-12 in YAML with `$defs` for **bundle_manifest** (data bundle after alignment/assembly) and **experiment** (train/test orchestration).
- Examples: `examples/bundle_manifest.minimal.yaml`, `examples/experiment.train.minimal.yaml`, `examples/experiment.test.minimal.yaml`.

**Important:** Older Python paths in `train_all_data.py` / `test_all_data.py` still reference filenames like `isoquant_filtered.gtf` and `isoquant.isoquant_filtered.gtf.tmap`. The new `rnaseq_pipeline` writes `isoquant.gtf` and `stringtie.gtf` — **update paths or symlink** when switching data dirs.

---

## 3. Reference genomes and annotations (quick reference)

### GENCODE (human)

- **Match FASTA and GTF** (same release, same region class: CHR vs PRI vs ALL).
- **Default recommendation:** **Basic** annotation (`*.basic.annotation.gtf`) for “main” use; **Comprehensive** if you need full isoform diversity.
- **PRI basic** if using **primary assembly** FASTA; **CHR basic** if only main chromosomes.
- Source: [GENCODE Human](https://www.gencodegenes.org/human/).

### RefSeq (NCBI)

- Matched pair from the same assembly folder, e.g. [GCF_000001405.40 GRCh38.p14](https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.40_GRCh38.p14/):
  - Genome: `*_genomic.fna.gz`
  - Annotation: `*_genomic.gtf.gz`
- Do **not** mix RefSeq FASTA with Ensembl/GENCODE GTF without knowing the consequences.

### Ensembl

- **FASTA:** e.g. `Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz` from the release `fasta/homo_sapiens/dna/` tree.
- **GTF:** e.g. `Homo_sapiens.GRCh38.<release>.chr.gtf.gz` for chromosome-only; full `.gtf.gz` if you use toplevel/extended regions.
- Source examples: [Ensembl GRCh38 DNA](https://ftp.ensembl.org/pub/release-115/fasta/homo_sapiens/dna/), [GTF](https://ftp.ensembl.org/pub/release-115/gtf/homo_sapiens/).

---

## 4. Short-read SRA downloads (`scripts/download_sra_encode10_fastq.sh`)

- Discovers `SRR*` folder names under `ENCODE10_DIR` (default `/datadisk1/shared/data/encode10`).
- Uses **sratoolkit** (default `SRATOOLKIT_BIN=/datadisk1/shared/tools/sratoolkit/sratoolkit.2.10.5-centos_linux64/bin`).
- **`prefetch`** then **`fasterq-dump`** (no `--progress` on fasterq-dump in 2.10.x — removed from script).
- **Size limit:** `prefetch` defaults to **`--max-size` 20G**; large runs (e.g. SRR534307) are **skipped** unless raised. The script sets:
  - `PREFETCH_MAX_SIZE` (default **`100G`**) passed as **`-X "${PREFETCH_MAX_SIZE}"`**
  - **`prefetch -p`** for progress
- Output: default `${REPO}/fastq/sr/<SRR>/` with paired `*_1.fastq`, `*_2.fastq`.

---

## 5. `rnaseq_pipeline` package (`src/rnaseq_pipeline/`)

Python package: **FASTQ → sorted BAM → StringTie + (IsoQuant or Scallop2) → optional gtfformat → GFFCompare**. Mirrors the old `generate-assemblies.sh` (nanopore), `generate-assemblies-pacbio.sh`, `generate_sr_assemblies.sh` logic.

### 5.0 Primary path: batch **data bundles** (Telos prep)

End-to-end bundle generation is scripted; strand inference is **optional** and not required for this flow.

1. **Reference assets per annotation** (GENCODE / Ensembl / RefSeq under `genome/{gencode,ensembl,refseq}/`):  
   `scripts/prepare_all_genome_annotations.sh`  
   (or `scripts/genome_prepare.sh --profile gencode|ensembl|refseq` for one set). Produces `genome/derived/<profile>/` (sorted BED12 for RSeQC if needed, splice-aware HISAT2 index for short reads).

2. **All FASTQ modalities → bundles + `bundle_manifest.yaml`:**  
   `scripts/run_all_fastq_bundles.sh`  
   - Layout: `data/bundles/<REF_ID>/sr/<SRR>/`, `ont_cdna/`, `ont_drna/`, `pacbio/` (each folder is one `rnaseq_pipeline` `--work-dir`).  
   - **`ANNOTATION_PROFILE=gencode|ensembl|refseq`** or **`all`** (three full passes over all samples).  
   - Short reads: **`HISAT2_STRANDNESS`** defaults to **`RF`** (ENCODE-style directional); set empty to align unstranded, or choose `FR` if your cohort demands it—no separate infer step required.  
   - After each successful sample, **`scripts/write_bundle_manifest.py`** is run and **fails the batch** if the manifest cannot be written (aligned with `schemas/telos_data_and_experiment.schema.yaml` § `bundle_manifest`).

### 5.1 High-level flow (`run`)

1. **Align** (unless `--skip-align`): **minimap2** for long-read presets, **HISAT2** for `short_paired` → **coordinate-sorted BAM** + **index**.
2. **StringTie** → `stringtie.gtf` (`-L` for nanopore/pacbio).
3. **Second assembler:** **IsoQuant** → `isoquant.gtf` + `isoquant_transcript_model_tpm.tsv` (nanopore/pacbio), or **Scallop2** → `scallop2.gtf` (short reads).
4. **Optional `gtfformat`** — TPM merge into IsoQuant GTF if `gtfformat` path is set in config.
5. **GFFCompare** — per assembly vs `--ref-gtf`, outputs under `work_dir/gffcmp/` (prefixes `stringtie`, `isoquant` or `scallop2`).

Tools are invoked via **`conda run -n <env> --no-capture-output`** (default env **`irtesam-berth`**), see `exec_env.py`.

### 5.2 File-by-file

| File | Purpose |
|------|---------|
| `__init__.py` | Package docs + re-exports (`LibraryPreset`, `NanoporeLibraryKind`, `RnaseqToolConfig`, `RnaseqAssemblyPipeline`, `PipelineResult`, `build_hisat2_index`). |
| `__main__.py` | Entry for `python -m rnaseq_pipeline` → `cli.main()`. |
| `config.py` | Defaults: paths to StringTie, GFFCompare, minimap2, HISAT2, `hisat2-build`, `hisat2-inspect`; threads; **`LibraryPreset`**; **`NanoporeLibraryKind`** (cdna vs drna); **`minimap2_ax_and_extra()`**; `hisat2_index` prefix; `hisat2_rna_strandness`; `hisat2_extra_args` (default **`--dta`**); optional `gtfformat`. |
| `exec_env.py` | `conda_run_cmd()` wrapper. |
| `fastq_input.py` | `discover_fastq()` — file or directory; pairs `*_1`/`*_2` or `R1`/`R2`. |
| `align.py` | `align_to_sorted_bam()`, `index_bam()` — bash pipes minimap2\|sort or hisat2\|sort. |
| `assemble.py` | StringTie, IsoQuant (single run; no “all models” pass), gtfformat, Scallop2. |
| `gffcompare_run.py` | Batch gffcompare into `gffcmp/`. |
| `hisat2_index.py` | `build_hisat2_index()` — optional GTF → `extract_splice_sites.py` / `extract_exons.py` from HISAT2 dir, then `hisat2-build`, then `hisat2-inspect -s`. |
| `pipeline.py` | `RnaseqAssemblyPipeline.run()` orchestrates everything; `PipelineResult` paths. |
| `cli.py` | Subcommands **`build-hisat2-index`** and **`run`**. |

### 5.3 Aligner defaults (implemented)

- **ONT cDNA:** minimap2 **`-ax splice`** (per user; minimap2 RNA/splice docs).
- **ONT dRNA:** **`-ax splice`** + **`-uf -k14`**.
- **PacBio RNA:** **`-ax splice:hq`**.
- **HISAT2 (short reads):** append **`--rna-strandness`** if `hisat2_rna_strandness` set; extra args default **`--dta`** for StringTie-friendly alignments.

**HISAT2 index:** `hisat2_index` is the **prefix** passed to `hisat2 -x` (output basename of `hisat2-build`, no `.ht2` suffix). Build once per genome; same assembly as BAM/GTF.

**Strandedness:** Batch driver **`run_all_fastq_bundles.sh`** passes **`--hisat2-strandness RF`** by default for short reads. Override with **`HISAT2_STRANDNESS=FR`** or **`HISAT2_STRANDNESS=`** (unstranded) if needed. Optional QA: `scripts/infer_strandedness_sr_fastq.sh` + RSeQC (not part of the default bundle workflow).

### 5.4 Tool paths (defaults in `config.py`)

- Minimap2: `/datadisk1/shared/tools/minimap2/minimap2`
- HISAT2: `/datadisk1/shared/tools/hisat2/hisat2-2.2.0/hisat2`
- `hisat2-build` / `hisat2-inspect`: same directory as `hisat2`
- StringTie: `/datadisk1/ixk5174/tools/stringtie-3.0.3.Linux_x86_64/stringtie`
- GFFCompare: `/datadisk1/ixk5174/tools/gffcompare-0.12.10.Linux_x86_64/gffcompare`

User also specified: **IsoQuant** → `isoquant.py` on PATH in conda; **Scallop2** → `scallop2` on PATH.

### 5.5 How to run

From repo root:

```bash
export PYTHONPATH=src
cd /datadisk1/ixk5174/project_repo/Telos-test
```

**Build HISAT2 index (short reads):**

```bash
python -m rnaseq_pipeline build-hisat2-index \
  --ref-fasta /path/to/GRCh38.primary_assembly.genome.fa \
  --index-prefix /path/to/index/GRCh38_primary \
  --ref-gtf /path/to/gencode.annotation.gtf
```

**Full pipeline — nanopore example:**

```bash
python -m rnaseq_pipeline run \
  --preset nanopore \
  --nanopore-library cdna \
  --fastq fastq/sample_or_dir \
  --work-dir data/out_sample \
  --ref-fasta /path/to/genome.fa \
  --ref-gtf /path/to/ref.annotation.gtf
```

**Full pipeline — short reads:**

```bash
python -m rnaseq_pipeline run \
  --preset short_paired \
  --fastq fastq/sr/SRR123 \
  --work-dir data/out_SRR123 \
  --ref-fasta /path/to/genome.fa \
  --ref-gtf /path/to/ref.annotation.gtf \
  --hisat2-index /path/to/index/GRCh38_primary \
  --hisat2-strandness RF
```

**Skip alignment** (use existing sorted BAM): `--skip-align --bam /path/to/sorted.bam` (CLI still requires `--fastq`; pipeline ignores it when skipping align — pass any valid path if needed).

```bash
python -m rnaseq_pipeline run --help
python -m rnaseq_pipeline build-hisat2-index --help
```

### 5.6 Outputs (per `work_dir`)

- `align/aln.sorted.bam` + `.bai` (unless `--skip-align` with external BAM)
- `stringtie.gtf`
- `isoquant.gtf` + `isoquant_transcript_model_tpm.tsv` **or** `scallop2.gtf`
- `gffcmp/` — GFFCompare stats, `.tmap`, etc.

---

## 6. Earlier “unused files” scan (informal)

Files not wired into `run-all.sh` / core train loop included things like: `explore.py`, `comparative_analysis.py`, `extract_false_negatives.py`, some plotters only used manually, `train_kmer_embeddings.py` as optional embedding prep, etc. User moved some to **`experimental/`**. Treat **`plotters/calculate_true_false_stats.py`** as imported by other plotters even if not run directly.

---

## 7. `run-all.sh` (reference)

Runs `train_all_data.py`, `test_all.py`, then various plotters under `src/plotters/`. Conda env name **`berth`** in that script — user pipeline conda is **`irtesam-berth`** for `rnaseq_pipeline`; align as needed.

---

## 8. Open / follow-up items

- Wire **`bundle_manifest.yaml`** paths from **`data/bundles/`** into **`install.py`** / `train_all_data.py` (or drive both from **experiment YAML**).
- Replace hardcoded dataset tables in `train_all_data.py` / `test_all.py` with **experiment YAML** + single CLI.
- If **`gtfformat`** is required for IsoQuant TPM in your workflow, set path in `RnaseqToolConfig` / extend CLI consistently.
- **Telos v2:** see §10 — optional next steps include deeper benchmark tooling (feature ablation, window sweeps, paper-style plots per `docs/Telos-v2-implementation-plan.md` Phase 6), site-level PR in benchmark, and tighter coupling to bundle manifests.

---

## 9. Repo paths (this workspace)

- Project root: `/datadisk1/ixk5174/project_repo/Telos-test`
- RNA-seq package: `src/rnaseq_pipeline/`
- **Telos v2 package:** `src_v2/telos_v2/` (run with `PYTHONPATH=src_v2`)
- Canonical v2 plan / checklist: `docs/Telos-v2-implementation-plan.md`
- Schemas: `schemas/telos_data_and_experiment.schema.yaml`
- Examples: `examples/*.yaml` (includes `examples/telos_v2_train_predict.sh`)
- SRA download: `scripts/download_sra_encode10_fastq.sh`
- Reference prep (all annotations): `scripts/prepare_all_genome_annotations.sh`, `scripts/genome_prepare.sh`
- Batch bundles: `scripts/run_all_fastq_bundles.sh`, `scripts/write_bundle_manifest.py`
- ENCODE10 accession folders (local): `/datadisk1/shared/data/encode10` (SRR307903, SRR307911, …)

---

## 10. Telos v2 (`src_v2/telos_v2/`) — current implementation (handoff)

v2 is an **isolated** codebase: **do not** change legacy `src/` for new Telos ML behavior; implement under `src_v2/`.

### 10.1 How to run

From repo root:

```bash
export PYTHONPATH=/datadisk1/ixk5174/project_repo/Telos-test/src_v2
python -m telos_v2.cli --help
python -m telos_v2.cli train --help
python -m telos_v2.cli predict --help
python -m telos_v2.cli benchmark --help
```

**Dependencies:** BAM feature path uses **`pysam`**. Stage II training uses **`lightgbm`**. YAML configs need **`pyyaml`**. Optional PR plots use **`matplotlib`**.

### 10.2 CLI commands (`cli.py`)

| Command | Role |
|--------|------|
| **`train`** | Preflight → candidates → Stage I RF (TSS/TES) → cov (`gtfformat get-cov`) → Stage II LGBM with tmap labels (`=` positive) → models + ranked TSV + `train_metrics.json` + summaries. |
| **`predict`** | Same feature path without ref/tmap; loads `model_dir`; writes ranked TSV, sites scored, filtered GTF. |
| **`benchmark`** | YAML-driven: train once (or `train.mode: skip` + `model_dir`) → predict per test row → optional classification metrics + **transcript PR vs abundance baseline** when each test has **`tmap`**. |
| **`filter-gtf`** | Wrapper around external **gtfformat** remove-fp / remove-fp-threshold (separate from core train/predict). |

Train/predict take **`--config`** (YAML/JSON); see `src_v2/configs/stage1.defaults.yaml`. Benchmark takes a single **`--config`** (e.g. `src_v2/configs/benchmark.example.yaml`, `benchmark.sr.refseq.train_SRR307903.yaml`).

### 10.3 Package layout (modules)

| Area | Path | Notes |
|------|------|--------|
| Preflight + dirs | `validation/preflight.py` | BAM/GTF/model checks; `ensure_run_layout` → `models/`, `predictions/`, `filtered/`, `reports/`. |
| Candidates | `candidates/` + `backends/gtfformat.py` | TSSTES / GTF transcript sources; cov table via rnaseqtools. |
| Features | `features/stage1.py`, `features/stage2.py` | BAM-derived site features; Stage II merge from cov + TSS/TES probs. |
| Labels | `labels/site_labels.py`, `labels/transcript_labels.py` | Proximity labels; tmap `class_code == '='` → positive. |
| Models | `models/stage1_{train,predict}.py`, `stage2_{train,predict}.py`, `chrom_split.py` | RF Stage I; LGBM Stage II; chrom split policy `chr1-10` etc. |
| Postprocess | `postprocess/filter_gtf.py` | Threshold filtered GTF from ranked scores. |
| Reporting | `reporting/run_manifest.py`, `reporting/summary.py` | `run_manifest.json`; `summary.md` (train); `summary.md` + `predict_summary.md` (predict). |
| Evaluation | `evaluation/pr_ranking.py` | Sklearn **PR curves + AUPR**: model `pred_prob` vs **abundance baseline** (`coverage` from cov TSV). Used by benchmark. |
| Config | `config_loader.py`, `config_models.py` | Nested YAML access; dataclasses for IO. |

### 10.4 Primary artifacts

**Train:** `models/` (Stage I joblib bundles, Stage II model + feature JSON), `predictions/sites.scored.tsv`, `predictions/transcripts.ranked.tsv`, `predictions/cov.tsv` (name configurable), `reports/run_manifest.json`, `reports/train_metrics.json`, `reports/summary.md`.

**Predict:** `predictions/*`, `filtered/transcripts.filtered.gtf`, `reports/run_manifest.json`, `reports/summary.md`, `reports/predict_summary.md`.

**Benchmark:** `<outdir>/reports/benchmark_summary.tsv`, `benchmark_summary.json`, `benchmark_summary.md`, `run_manifest.json`. Per successful test with **tmap**: **`<test_predict_outdir>/reports/pr/`** — `transcript_pr_model_pr.tsv`, `transcript_pr_baseline_pr.tsv`, `transcript_pr_aupr_summary.tsv`, optional `transcript_pr.png`.

**Benchmark YAML (`analysis`):**

- **`analysis.enabled`**: sklearn classification metrics on ranked + tmap (accuracy, ROC-AUC, threshold AUPR).
- **`analysis.pr_vs_baseline`**: independent flag; **`enabled`**, **`abundance_column`** (default `coverage`), **`plot`**. Runs if predict succeeded and test has **`tmap`** and cov file exists.

### 10.5 Tests

- `tests/test_telos_v2/test_summary.py` — Markdown summaries.
- `tests/test_telos_v2/test_pr_ranking.py` — PR / AUPR helpers.

Run: `PYTHONPATH=src_v2 python -m unittest discover -s tests/test_telos_v2 -v`

### 10.6 Done vs still open (vs `Telos-v2-implementation-plan.md`)

**In place:** scaffold CLI; preflight; candidates + Stage I/II features and training/predict; filtered GTF; run manifest; train metrics JSON; human-readable summaries; benchmark matrix with classification + **transcript PR vs coverage baseline**; evaluation module for PR; example shell script.

**Not done or partial:** Phase 6 “paper” extras (feature ablation runner, window-size sensitivity sweeps, aggregated plot pipelines like legacy `plotters/`); optional **site-level** PR inside benchmark (helper `site_pr_vs_baseline` exists but is not wired to benchmark); JSON Schema validation for benchmark YAML; Nextflow / HTML dashboards (explicitly post–v2.0 in the plan).

---

*Last updated: April 2026 — RNA-seq bundle workflow + Telos v2 status for continuation.*
