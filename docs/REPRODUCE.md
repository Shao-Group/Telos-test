# Reproduce all Telos paper results on a clean machine

This is the authoritative execution guide. Run commands from the Telos-repro
repository root. The workflow deliberately keeps the human cell-line, mouse,
and tissue bundle trees separate.

## 1. Scope and execution order

The complete reproduction consists of:

1. Build 66 human bundles: 22 datasets under each of GENCODE, RefSeq, and Ensembl.
2. Build four mouse and four tissue bundles.
3. Run the 28-cell main matrix: four modalities times GENCODE→GENCODE plus the
   six cross-annotation directions.
4. Run the four-cell RefSeq→GENCODE subset used by the RefSeq-novel evaluation.
5. Build augmented references and augmented-reference TMAPs, then run novel Phase A.
6. Reuse human GENCODE models for mouse and tissue evaluation.
7. Run the feature-window sweep and Stage I feature importance experiment.
8. Evaluate RefSeq-novel results.
9. Regenerate registered bar figures, Novel Phase A figures, and the main PR/Jaccard figures.

The full run is compute- and storage-intensive. Use a machine or scheduler allocation
with enough space for FASTQs, three human alignment/assembly trees, model outputs, and
temporary feature caches. The retained result tree alone is substantially larger than
100 GB; allow terabyte-scale working space for a from-FASTQ rebuild.

## 2. Clone and pin both repositories

Set the two public repository URLs and the commits selected for the release. Do not
reproduce from moving branches without recording their resolved SHAs.

```bash
export TELOS_REPRO_GIT_URL=<public-Telos-repro-git-url>
export TELOS_GIT_URL=<public-Telos-product-git-url>
export TELOS_REPRO_COMMIT=<release-commit-or-tag>
export TELOS_COMMIT=<compatible-Telos-commit-or-tag>

git clone "$TELOS_REPRO_GIT_URL" Telos-repro
git clone "$TELOS_GIT_URL" Telos
git -C Telos-repro checkout "$TELOS_REPRO_COMMIT"
git -C Telos checkout "$TELOS_COMMIT"
cd Telos-repro

git rev-parse HEAD
git -C ../Telos rev-parse HEAD
```

Before release, replace the URL/commit placeholders above with the public repositories
and release pins. The two printed SHAs belong in the reproduction log.

## 3. Create the software environments

The main environment contains Telos and plotting dependencies. Snakemake creates the
per-rule bioinformatics environments under `workflow/envs/`.

```bash
conda env create -f environment.yml
conda activate telos-repro

# Needed to drive the workflow and download SRA inputs.
conda install -c conda-forge -c bioconda \
  snakemake-minimal sra-tools gffcompare=0.12.10 ncbi-datasets-cli

python -m pip install -e ../Telos
python -m pip install -e .
```

Verify the environment before downloading or computing:

```bash
python -c "import telos, telos_repro, numpy, pandas, pysam, sklearn, xgboost, lightgbm"
telos-repro --version
telos-repro list -v
snakemake --version
gffcompare --version
```

If Conda cannot solve the machine-exported `environment.yml`, create a Python 3.12
environment and install the same top-level packages listed in that file, then install
both repositories editable as above. Record `conda list --explicit` in the run log.

## 4. Configure machine-local paths

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Edit the ignored `configs/paths.yaml`. Relative paths resolve from this repository root.
An absolute output disk is also supported.

```yaml
bundles_root: data/paper_bundles
genome_root: genome
fastq_root: fastq
runs_root: runs
figures_root: plot_v2
gffcompare_bin: gffcompare
telos_stage1_cache_dir: runs/telos_stage1_feature_cache
backend: telos
telos_checkout: ../Telos
telos_pin_sha: <same-value-as-TELOS_COMMIT>
```

`telos_pin_sha` records the intended pin; also verify the checkout explicitly:

```bash
test "$(git -C ../Telos rev-parse HEAD)" = "$(git -C ../Telos rev-parse "$TELOS_COMMIT^{commit}")"
```

For the commands below, define convenient absolute roots from the configured defaults:

```bash
export REPRO_ROOT="$PWD"
export RUNS_ROOT="$REPRO_ROOT/runs"
export FIGURES_ROOT="$REPRO_ROOT/plot_v2"
export HUMAN_BUNDLES="$REPRO_ROOT/data/paper_bundles"
export MOUSE_BUNDLES="$REPRO_ROOT/data/paper_mouse_bundles"
export TISSUE_BUNDLES="$REPRO_ROOT/data/paper_tissue_bundles"
export GFFCOMPARE=gffcompare
```

If `runs_root` or `figures_root` points elsewhere, set `RUNS_ROOT` and `FIGURES_ROOT`
to those exact absolute directories instead.

## 5. Download reads and references

Use [DATA.md](DATA.md) for the accession list and normalized filenames. The complete
human sample mapping is already encoded in
`workflow/config/samples.paper-human.example.yaml`; mouse and tissue have matching
paper templates. A preflight check later will report every missing file.

Download the ten paired short-read SRA runs with `prefetch` and `fasterq-dump`:

```bash
mkdir -p fastq/sr
for acc in SRR307903 SRR307911 SRR315323 SRR315334 SRR387661 \
           SRR534291 SRR534307 SRR534319 SRR545695 SRR545723; do
  prefetch --max-size 100G --output-directory fastq/sr "$acc"
  fasterq-dump --split-files --threads 8 \
    --outdir "fastq/sr/$acc" "fastq/sr/$acc/$acc.sra"
  mv "fastq/sr/$acc/${acc}_1.fastq" "fastq/sr/$acc/${acc}.sra_1.fastq"
  mv "fastq/sr/$acc/${acc}_2.fastq" "fastq/sr/$acc/${acc}.sra_2.fastq"
done
```

Different SRA Toolkit versions may use the configured SRA cache instead. If the explicit
path is absent, pass the accession itself to `fasterq-dump`; the required final FASTQ
names are unchanged.
Download ENCODE and community long-read files and normalize their names exactly as shown
in the paper sample templates. Download the four tissue and four mouse inputs likewise.

Download and normalize references with the provider commands in
[DATA.md](DATA.md#reference-releases-and-normalized-paths). The final paths are:

```text
genome/gencode/GRCh38.primary_assembly.genome.fa
genome/gencode/gencode.v49.primary_assembly.basic.annotation.gtf
genome/ensembl/Homo_sapiens.GRCh38.dna.primary_assembly.fa
genome/ensembl/Homo_sapiens.GRCh38.115.chr.gtf
genome/refseq/GCF_000001405.40_GRCh38.p14_genomic.fna
genome/refseq/GCF_000001405.40_GRCh38.p14_genomic.gtf
genome/mouse/GRCm39.primary_assembly.genome.fa
genome/mouse/gencode.vM38.primary_assembly.basic.annotation.gtf
```

Do not mix annotation releases or primary-assembly FASTAs. Confirm that each GTF's
sequence identifiers match its configured FASTA before starting the large workflow.
The two NA12878 files require the exact frozen Guppy 4.2.2 inputs; see the explicit
provenance warning in [DATA.md](DATA.md#human-long-reads).
Record checksums for all inputs:

```bash
find fastq genome -type f \( -name '*.fastq' -o -name '*.fastq.gz' \
  -o -name '*.fa' -o -name '*.fna' -o -name '*.gtf' \) -print0 \
  | sort -z | xargs -0 sha256sum > input.sha256
```

## 6. Preflight all paper configs

The example templates are directly runnable when the normalized files above exist.
Copy them first if machine-specific edits are needed, and update each config's
`samples_file` value to point at the copied sample file.

```bash
python -c 'import yaml; p="workflow/config/samples.paper-human.example.yaml"; d=yaml.safe_load(open(p)); assert len(d["samples"]) == 66; print("human sample rows:", len(d["samples"]))'

for cfg in workflow/config/config.paper-human.example.yaml \
           workflow/config/config.paper-mouse.example.yaml \
           workflow/config/config.paper-tissue.example.yaml; do
  snakemake -s workflow/Snakefile --configfile "$cfg" --use-conda -n
done
```

Every dry-run must finish by displaying a DAG. Missing FASTQ/reference errors should be
fixed before launching any compute.

## 7. Build human, mouse, and tissue bundles

Run the three workflows sequentially because human and tissue intentionally reuse the
same GENCODE-derived reference/index paths.

```bash
snakemake -s workflow/Snakefile \
  --configfile workflow/config/config.paper-human.example.yaml \
  --use-conda --cores 64 --rerun-incomplete --printshellcmds

snakemake -s workflow/Snakefile \
  --configfile workflow/config/config.paper-mouse.example.yaml \
  --use-conda --cores 64 --rerun-incomplete --printshellcmds

snakemake -s workflow/Snakefile \
  --configfile workflow/config/config.paper-tissue.example.yaml \
  --use-conda --cores 64 --rerun-incomplete --printshellcmds
```

Validate manifest counts:

```bash
test "$(find "$HUMAN_BUNDLES" -name bundle_manifest.yaml | wc -l)" -eq 66
test "$(find "$MOUSE_BUNDLES" -name bundle_manifest.yaml | wc -l)" -eq 4
test "$(find "$TISSUE_BUNDLES" -name bundle_manifest.yaml | wc -l)" -eq 4
```

The mouse/tissue evaluators consume a flat `root/{sr,cdna,drna,pacbio}` view. Create
compatibility links to the canonical Snakemake sample directories:

```bash
mkdir -p data/mouse data/tissue

ln -s "$MOUSE_BUNDLES/GRCm39_gencodeM38/sr/mouse_sr" data/mouse/sr
ln -s "$MOUSE_BUNDLES/GRCm39_gencodeM38/ont_cdna/mouse_cdna" data/mouse/cdna
ln -s "$MOUSE_BUNDLES/GRCm39_gencodeM38/ont_drna/mouse_drna" data/mouse/drna
ln -s "$MOUSE_BUNDLES/GRCm39_gencodeM38/pacbio/mouse_pacbio" data/mouse/pacbio

ln -s "$TISSUE_BUNDLES/GRCh38_gencode49/sr/tissue_sr" data/tissue/sr
ln -s "$TISSUE_BUNDLES/GRCh38_gencode49/ont_cdna/tissue_cdna" data/tissue/cdna
ln -s "$TISSUE_BUNDLES/GRCh38_gencode49/ont_drna/tissue_drna" data/tissue/drna
ln -s "$TISSUE_BUNDLES/GRCh38_gencode49/pacbio/tissue_pacbio" data/tissue/pacbio
```

If those link names already exist, inspect them and remove only the stale links before
rerunning `ln -s`; do not delete bundle directories.

## 8. Run the main 28-cell benchmark

Use a new, empty `runs_root` on the new machine. The explicit pair list reproduces the
retained result scope: GENCODE→GENCODE plus all six cross-annotation directions. It does
not add the unused RefSeq→RefSeq or Ensembl→Ensembl diagonal cells.

```bash
telos-repro run cross_annotation_repro -- \
  --bundles-root "$HUMAN_BUNDLES" \
  --stage1-config configs/stage1.defaults.yaml \
  --annotation-pairs \
    gencode-gencode gencode-refseq gencode-ensembl \
    refseq-gencode refseq-ensembl \
    ensembl-gencode ensembl-refseq \
  --max-parallel-trains 4 \
  --max-parallel-cells 4 \
  --max-parallel-tests 4 \
  --total-cpus 64
```

For a fully fresh feature extraction, use `configs/stage1.nocache.yaml` and unset
`TELOS_STAGE1_CACHE_DIR`. For a practical full reproduction, keep the configured cache;
it changes runtime, not the requested feature definitions.

Check the result:

```bash
test "$(find "$RUNS_ROOT/cross_annotation_repro" -path '*/reports/benchmark_summary.csv' | wc -l)" -eq 28
python -c 'import csv, os, pathlib; p=pathlib.Path(os.environ["RUNS_ROOT"])/"cross_annotation_repro/reports/cross_annotation_runs.csv"; r=list(csv.DictReader(p.open())); assert len(r)==28 and all(x["status"]=="ok" for x in r); print("cross cells: 28 ok")'
```

## 9. Run the RefSeq→GENCODE source for novel evaluation

This separate four-cell tree preserves the intended RefSeq-novel scope and avoids also
evaluating RefSeq→Ensembl cells from the main matrix.

```bash
telos-repro run cross_annotation_repro -- \
  --outdir "$RUNS_ROOT/cross-anno-refseq" \
  --bundles-root "$HUMAN_BUNDLES" \
  --stage1-config configs/stage1.defaults.yaml \
  --annotation-pairs refseq-gencode \
  --max-parallel-trains 4 \
  --max-parallel-cells 4 \
  --max-parallel-tests 4 \
  --total-cpus 64

test "$(find "$RUNS_ROOT/cross-anno-refseq" -path '*/reports/benchmark_summary.csv' | wc -l)" -eq 4
```

## 10. Build novel references and run novel Phase A

The augmented-reference step must see only the 66 human cell-line bundles. Augmented
TMAP generation defaults to GENCODE bundles, yielding 22 samples × 2 assemblers.

```bash
telos-repro run augment_novel_refs -- \
  --bundles-root "$HUMAN_BUNDLES" \
  --stage1-config configs/stage1.defaults.yaml \
  --out-root "$RUNS_ROOT/novel_ref_all" \
  --min-support 2

telos-repro run generate_augmented_tmaps -- \
  --refs-index "$RUNS_ROOT/novel_ref_all/reports/augmented_refs_index.csv" \
  --tmap-index-out "$RUNS_ROOT/novel_ref_all/reports/augmented_tmaps_index.csv" \
  --gffcompare-bin "$GFFCOMPARE" \
  --ref-ids GRCh38_gencode49

telos-repro run novel_phase_a_cross_annotation -- \
  --bundles-root "$HUMAN_BUNDLES" \
  --stage1-config configs/stage1.defaults.yaml \
  --augmented-index "$RUNS_ROOT/novel_ref_all/reports/augmented_refs_index.csv" \
  --augmented-tmap-index "$RUNS_ROOT/novel_ref_all/reports/augmented_tmaps_index.csv" \
  --annotation-pair gencode-gencode
```

Expected checks:

```bash
test "$(($(wc -l < "$RUNS_ROOT/novel_ref_all/reports/augmented_refs_index.csv") - 1))" -eq 66
test "$(($(wc -l < "$RUNS_ROOT/novel_ref_all/reports/augmented_tmaps_index.csv") - 1))" -eq 44
test "$(find "$RUNS_ROOT/novel_phase_a_cross_annotation" -path '*/reports/benchmark_summary.csv' | wc -l)" -eq 4
```

## 11. Run mouse and tissue transfer experiments

Both experiments reuse models from the main GENCODE shared-training tree; they do not
retrain on mouse or tissue data.

```bash
telos-repro run mouse_cross_species_gencode -- \
  --human-root "$RUNS_ROOT/cross_annotation_repro/_cross_annotation_shared_train" \
  --mouse-bundle-root "$REPRO_ROOT/data/mouse" \
  --mouse-ref-gtf "$REPRO_ROOT/genome/mouse/gencode.vM38.primary_assembly.basic.annotation.gtf" \
  --stage1-config configs/stage1.defaults.yaml

telos-repro run tissue_human_gencode -- \
  --human-root "$RUNS_ROOT/cross_annotation_repro/_cross_annotation_shared_train" \
  --tissue-bundle-root "$REPRO_ROOT/data/tissue" \
  --ref-gtf "$REPRO_ROOT/genome/gencode/gencode.v49.primary_assembly.basic.annotation.gtf" \
  --stage1-config configs/stage1.defaults.yaml

test "$(find "$RUNS_ROOT/mouse_cross_species_gencode" -path '*/reports/benchmark_summary.csv' | wc -l)" -eq 4
test "$(find "$RUNS_ROOT/tissue_human_gencode" -path '*/reports/benchmark_summary.csv' | wc -l)" -eq 4
```

## 12. Run the feature-window and feature-importance experiments

The window sweep runs eight window sizes for each of four modalities: 32 summaries.

```bash
telos-repro run human_gencode_feature_window -- \
  --bundles-root "$HUMAN_BUNDLES" \
  --stage1-config configs/stage1.defaults.yaml \
  --window-sizes 25 50 75 100 125 150 175 200 \
  --max-parallel-tests 3 \
  --max-parallel-data-types 4

telos-repro run stage1_feature_importance_gencode -- \
  --bundles-root "$HUMAN_BUNDLES" \
  --stage1-config configs/stage1.defaults.yaml \
  --n-repeats 3 \
  --random-state 42

test "$(find "$RUNS_ROOT/human_gencode_feature_window" -path '*/reports/benchmark_summary.csv' | wc -l)" -eq 32
test -s "$RUNS_ROOT/stage1_feature_importance_gencode/reports/feature_importance/stage1_builtin_importance_long.tsv"
test -s "$RUNS_ROOT/stage1_feature_importance_gencode/reports/feature_importance/stage1_permutation_importance_long.tsv"
```

## 13. Evaluate RefSeq-novel performance

```bash
telos-repro run evaluate_refseq_novel -- \
  --root "$RUNS_ROOT/cross-anno-refseq" \
  --refseq-gtf "$REPRO_ROOT/genome/derived/GRCh38_refseq_p14/annotation.gffcompare.gtf" \
  --cache-dir "$RUNS_ROOT/refseq_novel_eval/cache" \
  --outdir "$RUNS_ROOT/refseq_novel_eval/reports" \
  --gffcompare-bin "$GFFCOMPARE"

test "$(wc -l < "$RUNS_ROOT/refseq_novel_eval/reports/novel_eval_summary.tsv")" -eq 217
test "$(wc -l < "$RUNS_ROOT/refseq_novel_eval/reports/novel_stage1_by_test.tsv")" -eq 145
test "$(wc -l < "$RUNS_ROOT/refseq_novel_eval/reports/novel_transcript_pr_by_test.tsv")" -eq 73
```

The evaluator requires the gffcompare-safe RefSeq GTF generated and used by the bundle
workflow. If that file is stored elsewhere, pass its exact path; do not substitute a
different release.

## 14. Generate every result figure

The registered `all` target generates cross-annotation bars, mouse, tissue,
RefSeq-novel, feature-importance, and window figures. Novel Phase A and the main
PR/Jaccard driver are explicit additional commands.

```bash
telos-repro plot all
telos-repro plot novel_phase_a_cross

python -m experiments.plot_pr_curves_from_predictions \
  --root "$RUNS_ROOT/cross_annotation_repro" \
  --outdir "$FIGURES_ROOT/cross_annotation_repro" \
  --train-annotation gencode \
  --test-annotation gencode \
  --subset all \
  --recompute-jaccard
```

To regenerate PR/Jaccard outputs for cross-annotation pairings as supplemental material,
repeat the last command with the desired `--train-annotation` and `--test-annotation`.
See [the figure catalog](../figures/CATALOG.md) for output locations.

## 15. Final validation and provenance capture

```bash
telos-repro status -v
pytest -q

mkdir -p "$RUNS_ROOT/reproduction_metadata"
git rev-parse HEAD > "$RUNS_ROOT/reproduction_metadata/telos_repro_commit.txt"
git -C ../Telos rev-parse HEAD > "$RUNS_ROOT/reproduction_metadata/telos_commit.txt"
conda list --explicit > "$RUNS_ROOT/reproduction_metadata/conda-explicit.txt"
cp input.sha256 "$RUNS_ROOT/reproduction_metadata/input.sha256"
cp configs/paths.yaml "$RUNS_ROOT/reproduction_metadata/paths.used.yaml"
cp configs/stage1.defaults.yaml "$RUNS_ROOT/reproduction_metadata/stage1.used.yaml"
```

Review every run index for a non-`ok` status and retain the logs. Publication results
should be taken from machine-readable CSV/TSV files, not read back from PDF pixels.

## Restarting safely

- Snakemake: rerun with `--rerun-incomplete`; completed outputs are reused.
- Benchmarks: preserve the failed tree for diagnosis, then rerun failed work into a new
  output root. Do not mix historical `telos_v2` outputs with current `telos_repro` outputs.
- Feature cache: reuse only when BAM/GTF/config inputs are unchanged. Delete or redirect
  the cache when testing a changed feature definition.
- Do not use `scripts/legacy/run_exp1.sh` or `scripts/legacy/run_exp2.sh`; they are retained
  only as historical records and refer to machine-local paths and the removed `src_v2` tree.
