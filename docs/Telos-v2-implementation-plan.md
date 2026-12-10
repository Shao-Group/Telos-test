# Telos v2 Implementation Plan (Detailed Handoff)

This document is the canonical handoff plan for rebuilding Telos in a new code path without modifying legacy `src/`.

---

## 1) Scope and constraints

### Hard constraints

- Do **not** modify existing legacy implementation under `src/`.
- Implement all new work under `src_v2/`.
- Preserve Telos two-stage methodology:
  - Stage I: score candidate TSS/TES from BAM-derived features.
  - Stage II: score transcript correctness using Stage I outputs + transcript features.

### User-facing goals

- A simple, robust CLI that a reviewer can run on a clean machine.
- Primary outputs must be obvious and directly useful:
  - `transcripts.ranked.tsv`
  - `transcripts.filtered.gtf`
  - `sites.scored.tsv`
- Strong preflight checks and clear error messages.
- Reproducible runs with complete run metadata.

### Scientific goals

- Keep training annotation-supervised, but inference annotation-free.
- Enable cross-annotation experiments (train with one annotation, evaluate with another).
- Capture hyperparameters and train/eval split configuration in outputs.

---

## 2) New codebase structure

Current scaffold created:

```
src_v2/
  README.md
  telos_v2/
    __init__.py
    cli.py
    config_models.py
    commands/
      __init__.py
      train.py
      predict.py
      benchmark.py
```

Target expanded structure (next implementation steps):

```
src_v2/telos_v2/
  cli.py
  config_models.py
  validation/
    preflight.py
  io/
    bam_io.py
    gtf_io.py
    tmap_io.py
  candidates/
    extract.py
  features/
    stage1.py
    stage2.py
  labels/
    site_labels.py
    transcript_labels.py
  models/
    stage1_train.py
    stage1_predict.py
    stage2_train.py
    stage2_predict.py
  postprocess/
    rank.py
    filter_gtf.py
  reporting/
    run_manifest.py
    summary.py
  benchmark/
    runner.py
    evaluation.py
    ablation.py
```

---

## 3) Command contract (must stay stable)

## `telos_v2 train`

Required:
- `--bam`
- `--gtf`
- `--ref-gtf`
- `--outdir`

Optional:
- `--tmap` (if absent, optionally generate via gffcompare in later phase)
- `--window-size` (default 100 to match manuscript wording)
- `--site-label-tolerance` (default 50 bp)
- `--split-policy` (`chr1-10` default for manuscript parity)
- `--seed`
- `--save-intermediates`

Expected artifacts:
- `models/stage1_tss_model.joblib`
- `models/stage1_tes_model.joblib`
- `models/stage2_model.joblib`
- `reports/run_manifest.json`
- `reports/train_metrics.json`
- `predictions/sites.scored.tsv`
- `predictions/transcripts.ranked.tsv`

## `telos_v2 predict`

Required:
- `--bam`
- `--gtf`
- `--model-dir`
- `--outdir`

Expected artifacts:
- `predictions/sites.scored.tsv`
- `predictions/transcripts.ranked.tsv`
- `filtered/transcripts.filtered.gtf`
- `reports/run_manifest.json`
- `reports/predict_summary.md`

## `telos_v2 benchmark`

Required:
- `--config`
- `--outdir`

Expected artifacts:
- per-run outputs for all matrix combinations
- aggregate tables: AuPR/ROC/precision-at-k
- annotation sensitivity report
- feature ablation report

---

## 4) Implementation phases (step-by-step)

## Phase 0: Scaffold (done)

- Create isolated package and CLI stubs.
- No behavior migration yet.

Acceptance criteria:
- `python -m src_v2.telos_v2.cli --help` works after path setup.
- Subcommands parse arguments and exit cleanly.

## Phase 1: Preflight and run layout

Tasks:
- Implement `validation/preflight.py`:
  - BAM exists
  - BAM index exists (`.bai` or CSI)
  - BAM is coordinate-sorted check
  - GTF parse sanity check
  - `ref_gtf` exists for train
- Implement deterministic output tree creation:
  - `models/`, `predictions/`, `filtered/`, `reports/`, optional `debug/`
- Implement `run_manifest.json` writer:
  - command + args + software versions + timestamp + git hash (if available)

Acceptance criteria:
- Bad inputs fail fast with actionable errors.
- Every run writes `reports/run_manifest.json`.

## Phase 2: Candidate and Stage I feature extraction

Tasks:
- Port candidate extraction logic (`TSS/TES` from input transcript GTF).
- Keep backend flexible:
  - use rnaseqtools `gtfformat TSSTES` first
  - abstract so pure-python replacement can be plugged later
- Port Stage I BAM feature extraction from legacy logic:
  - read start/end density
  - coverage before/after and deltas
  - soft-clip statistics
  - splice context and quality metrics
- Preserve exact feature names where possible to ensure backward comparability.

Acceptance criteria:
- Outputs deterministic candidate and feature tables.
- Unit test: same input gives same row counts and stable columns.

## Phase 3: Labels and Stage I models

Tasks:
- Implement site labeler:
  - positive if within tolerance of annotation-derived site on same strand
  - default tolerance 50 bp
- Implement Stage I model training:
  - independent TSS and TES classifiers
  - save feature list with model artifact
- Implement Stage I prediction writer:
  - `site_id`, `transcript_id`, `site_type`, `chrom`, `pos`, `strand`, `p_site`

Acceptance criteria:
- Train outputs both Stage I models and scored sites.
- Predict mode can load models and score sites without annotation input.

## Phase 4: Stage II features and transcript model

Tasks:
- Build transcript-level feature table from:
  - Stage I TSS/TES probabilities
  - transcript coverage/abundance features
  - transcript structure features (length/exon summary features)
- Training labels from tmap:
  - class code `=` as positive
  - others as negative (initial parity with manuscript workflow)
- Train Stage II model and score transcripts.
- Export ranked transcript table.

Acceptance criteria:
- `transcripts.ranked.tsv` always produced in train/predict.
- Stage II model load/save path stable and unambiguous.

## Phase 5: Filtered GTF output

Tasks:
- Implement configurable filtering policy:
  - threshold by `p_transcript`
  - optional top-k or FDR-style cutoff later
- Output `filtered/transcripts.filtered.gtf`.
- Add summary counts: kept/removed and distribution stats.

Acceptance criteria:
- Reviewer-visible final GTF always generated in predict mode.

## Phase 6: Benchmark + revision analyses

Tasks:
- Implement matrix runner for:
  - train annotation A, evaluate on annotation A/B/C
  - optional union/intersection annotation label sets
- Implement feature ablation runner:
  - drop feature groups and re-evaluate Stage I and Stage II
- Implement hyperparameter/window sensitivity runner:
  - window sizes (example: 50/100/200)
- Generate reproducible tables/plots and markdown report.

Acceptance criteria:
- Single benchmark config reproduces manuscript-style curves and revision analyses.

---

## 5) Output specification (minimal and clear)

Mandatory outputs per run:

- `predictions/sites.scored.tsv`
- `predictions/transcripts.ranked.tsv`
- `filtered/transcripts.filtered.gtf` (predict; optional in train but recommended)
- `reports/run_manifest.json`
- `reports/summary.md`

Optional (debug):

- `debug/candidates.tsv`
- `debug/stage1.features.parquet`
- intermediate joins and ablation traces

---

## 6) Why schema/config files are needed (and how to keep them user-friendly)

Reviewer and reproducibility reasons:

- Multi-annotation experiments are a matrix problem; positional CLI args become error-prone.
- A config file captures all variables needed to reproduce a run:
  - annotation source and version
  - split policy
  - hyperparameters
  - dataset mapping

But to avoid user burden:

- Keep only **one** required experiment config for `benchmark`.
- `train` and `predict` should work fine from CLI args only (no YAML required).
- Provide starter templates and examples.

Recommended approach:

- `train/predict`: no YAML required for normal users.
- `benchmark`: one YAML file only.
- Optional JSON schema validation only for benchmark mode.

---

## 7) Schema minimization strategy

To avoid “too many YAML files,” use only:

1. `benchmark.experiment.yaml` (for matrix runs)  
2. Optional `model.defaults.yaml` (advanced users only; can be skipped initially)

Do **not** require separate schemas for basic training and inference runs.

---

## 8) Migration strategy from legacy code

Principle: copy logic, not architecture.

- Port computation logic from legacy scripts into module functions.
- Avoid carrying over:
  - global singleton config object
  - pickle-centric hidden state
  - script-to-script subprocess orchestration
- Keep external behavior parity where scientifically required:
  - two-stage flow
  - site tolerance defaults
  - stage split defaults for manuscript comparability

---

## 9) Risk register and mitigations

Risk: feature drift vs old implementation  
Mitigation: snapshot feature column names and summary stats in parity tests.

Risk: confusing annotation claims  
Mitigation: exact wording in docs:
- "annotation-supervised training"
- "annotation-free inference"

Risk: reviewer cannot find final outputs  
Mitigation: enforce mandatory ranked TSV and filtered GTF outputs.

Risk: 0 candidates crash pipeline  
Mitigation: explicit guard with informative termination and suggestions.

---

## 10) Definition of done (v2 initial release)

Must have:

- working `train`, `predict`, `benchmark` commands
- robust input validation
- stable run manifest and summary report
- ranked transcript output + filtered GTF output
- benchmark support for at least one cross-annotation test
- documentation with exact command examples

Nice-to-have (post v2.0):

- nextflow wrapper
- additional model backends
- richer threshold calibration
- automated HTML report dashboards

---

## 11) Next immediate coding tasks (ordered)

1. Implement preflight validators and run directory creation.
2. Implement candidate extraction + Stage I feature table generation.
3. Implement Stage I training/prediction with saved feature lists.
4. Implement Stage II feature join + training/prediction.
5. Implement filtered GTF export.
6. Implement benchmark runner with one YAML config.
7. Add tests and docs examples.

