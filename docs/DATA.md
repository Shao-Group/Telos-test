# Public inputs and normalized local layout

Public reproduction starts from raw reads and released reference FASTA/GTF files.
Do not publish the generated BAM/GTF bundle trees as substitutes for the public inputs.
The complete command sequence is in [REPRODUCE.md](REPRODUCE.md).

## Bundle groups

Build three independent trees:

| Group | Config | Output root | Why separate |
|---|---|---|---|
| Human cell-line matrix | `workflow/config/config.paper-human.example.yaml` | `data/paper_bundles` | Exactly 22 samples × 3 annotations |
| Mouse transfer | `workflow/config/config.paper-mouse.example.yaml` | `data/paper_mouse_bundles` | Must not enter human matrix/novel sweeps |
| Tissue transfer | `workflow/config/config.paper-tissue.example.yaml` | `data/paper_tissue_bundles` | Must not enter cell-line tests |

The sample templates are complete and define the filenames the workflow expects.
Download files from their public providers, verify them, and rename or link them to
these normalized locations.

Primary provider entrypoints:

- NCBI reads: [Sequence Read Archive](https://www.ncbi.nlm.nih.gov/sra)
- ENCODE file accessions: [ENCODE data portal](https://www.encodeproject.org/)
- SG-NEx: [project release and AWS access instructions](https://github.com/GoekeLab/sg-nex-data)
- GENCODE human: [release 49](https://www.gencodegenes.org/human/release_49.html)
- GENCODE mouse: [release M38](https://www.gencodegenes.org/mouse/release_M38.html)
- Ensembl: [release 115 archive](https://sep2025.archive.ensembl.org/)
- RefSeq/GRCh38.p14: [NCBI Datasets genome packages](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-packages/genome/)

For an ENCFF file accession, the standard download form is
`https://www.encodeproject.org/files/<ENCFF>/@@download/<ENCFF>.fastq.gz`.
Record the response metadata and provider checksum rather than relying only on the URL.

## Human short reads

The canonical training sample is `SRR307903`; the other nine are held-out tests.

| Accession | Role | Required paired FASTQ prefix |
|---|---|---|
| SRR307903 | train | `fastq/sr/SRR307903/SRR307903.sra_{1,2}.fastq` |
| SRR307911 | test | `fastq/sr/SRR307911/SRR307911.sra_{1,2}.fastq` |
| SRR315323 | test | `fastq/sr/SRR315323/SRR315323.sra_{1,2}.fastq` |
| SRR315334 | test | `fastq/sr/SRR315334/SRR315334.sra_{1,2}.fastq` |
| SRR387661 | test | `fastq/sr/SRR387661/SRR387661.sra_{1,2}.fastq` |
| SRR534291 | test | `fastq/sr/SRR534291/SRR534291.sra_{1,2}.fastq` |
| SRR534307 | test | `fastq/sr/SRR534307/SRR534307.sra_{1,2}.fastq` |
| SRR534319 | test | `fastq/sr/SRR534319/SRR534319.sra_{1,2}.fastq` |
| SRR545695 | test | `fastq/sr/SRR545695/SRR545695.sra_{1,2}.fastq` |
| SRR545723 | test | `fastq/sr/SRR545723/SRR545723.sra_{1,2}.fastq` |

Retrieve these accessions with NCBI SRA Toolkit `prefetch` and `fasterq-dump`.
[REPRODUCE.md](REPRODUCE.md#5-download-reads-and-references) contains a complete loop.

## Human long reads

ENCFF identifiers are ENCODE file accessions. The NA12878 and SG-NEx inputs must be
obtained from their public project distributions. Preserve the biological input; the
right-hand column is only the normalized local filename consumed by the templates.

| Modality | ID | Role | Required local path |
|---|---|---|---|
| cDNA | ENCFF023EXJ | train | `fastq/cdna/ENCFF023EXJ.fastq.gz` |
| cDNA | ENCFF263YFG | test | `fastq/cdna/ENCFF263YFG.fastq.gz` |
| cDNA | NA12878-cDNA_All_Guppy_4.2.2 | test | `fastq/cdna/NA12878-cDNA_All_Guppy_4.2.2.fastq.gz` |
| cDNA | SGNex_K562_cDNA_replicate1_run3 | test | `fastq/cdna/SGNex_K562_cDNA_replicate1_run3.fastq.gz` |
| dRNA | NA12878-DirectRNA_All_Guppy_4.2.2 | train | `fastq/drna/NA12878-DirectRNA_All_Guppy_4.2.2.fastq.gz` |
| dRNA | ENCFF155CFF | test | `fastq/drna/ENCFF155CFF.fastq.gz` |
| dRNA | ENCFF771DIX | test | `fastq/drna/ENCFF771DIX.fastq.gz` |
| dRNA | SGNex_Hek293T_directRNA_replicate1_run1 | test | `fastq/drna/SGNex_Hek293T_directRNA_replicate1_run1.fastq.gz` |
| PacBio | ENCFF450VAU | train | `fastq/pacbio/ENCFF450VAU.fastq.gz` |
| PacBio | ENCFF370NFS | test | `fastq/pacbio/ENCFF370NFS.fastq.gz` |
| PacBio | ENCFF563QZR | test | `fastq/pacbio/ENCFF563QZR.fastq.gz` |
| PacBio | ENCFF694DIE | test | `fastq/pacbio/ENCFF694DIE.fastq.gz` |

Compressed FASTQs are accepted directly by the alignment tools and are the normalized
form used by the paper templates.

The repository currently preserves normalized names but not the original public object
IDs/checksums for the two NA12878 Guppy 4.2.2 files. Before a public release, recover
those exact object IDs and checksums from the original run records. For an immediate
second-machine reproduction, transfer the already-frozen raw FASTQs and verify them
against the source machine's `sha256sum`; do not silently replace them with a newer
NA12878 basecall.

## Mouse transfer inputs

| Sample ID used by workflow | Input files | Required paths |
|---|---|---|
| `mouse_sr` | ENCFF006WNS, ENCFF521IDK | `fastq/mouse/sr/<accession>.fastq.gz` |
| `mouse_cdna` | ENCFF683TBO | `fastq/mouse/cdna/ENCFF683TBO.fastq.gz` |
| `mouse_drna` | ENCFF765AEC | `fastq/mouse/drna/ENCFF765AEC.fastq.gz` |
| `mouse_pacbio` | ENCFF874VSI | `fastq/mouse/pacbio/ENCFF874VSI.fastq.gz` |

The two mouse short-read accessions are the ordered paired inputs in
`samples.paper-mouse.example.yaml`.

## Tissue transfer inputs

| Sample ID used by workflow | Input files | Required paths |
|---|---|---|
| `tissue_sr` | ENCFF431RAQ (R1), ENCFF008OVI (R2) | `fastq/tissue/sr/ENCFF431RAQ_R1.fastq.gz`, `ENCFF008OVI_R2.fastq.gz` |
| `tissue_cdna` | SRR31255649 | `fastq/tissue/cdna/SRR31255649.fastq` |
| `tissue_drna` | SRR36400176 | `fastq/tissue/drna/SRR36400176.fastq` |
| `tissue_pacbio` | ENCFF185VYD | `fastq/tissue/pacbio/ENCFF185VYD.fastq.gz` |

Use SRA Toolkit for SRR inputs and the ENCODE download endpoint for ENCFF inputs.

## Reference releases and normalized paths

| Reference | Required FASTA | Required annotation |
|---|---|---|
| GENCODE v49 / GRCh38 primary assembly | `genome/gencode/GRCh38.primary_assembly.genome.fa` | `genome/gencode/gencode.v49.primary_assembly.basic.annotation.gtf` |
| Ensembl release 115 / GRCh38 primary assembly | `genome/ensembl/Homo_sapiens.GRCh38.dna.primary_assembly.fa` | `genome/ensembl/Homo_sapiens.GRCh38.115.chr.gtf` |
| NCBI RefSeq GRCh38.p14 | `genome/refseq/GCF_000001405.40_GRCh38.p14_genomic.fna` | `genome/refseq/GCF_000001405.40_GRCh38.p14_genomic.gtf` |
| GENCODE M38 / GRCm39 primary assembly | `genome/mouse/GRCm39.primary_assembly.genome.fa` | `genome/mouse/gencode.vM38.primary_assembly.basic.annotation.gtf` |

Use matching FASTA/GTF releases exactly. In particular, do not align against one provider's
FASTA and silently label against another provider's contig namespace. Before running,
compare representative GTF sequence names with the matching FASTA index.

The workflow creates a gffcompare-safe transcript/exon-only GTF under
`genome/derived/<ref_id>/annotation.gffcompare.gtf`. The RefSeq-novel evaluator should
receive that same generated effective annotation.

Stable release downloads can be normalized with:

```bash
mkdir -p genome/gencode genome/ensembl genome/refseq genome/mouse

wget -P genome/gencode \
  https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/GRCh38.primary_assembly.genome.fa.gz \
  https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.primary_assembly.basic.annotation.gtf.gz
gzip -d genome/gencode/*.gz

wget -P genome/ensembl \
  https://ftp.ensembl.org/pub/release-115/fasta/homo_sapiens/dna/Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz \
  https://ftp.ensembl.org/pub/release-115/gtf/homo_sapiens/Homo_sapiens.GRCh38.115.chr.gtf.gz
gzip -d genome/ensembl/*.gz

datasets download genome accession GCF_000001405.40 \
  --include genome,gtf --filename genome/refseq/GRCh38.p14.zip
unzip genome/refseq/GRCh38.p14.zip -d genome/refseq/ncbi_package
cp genome/refseq/ncbi_package/ncbi_dataset/data/GCF_000001405.40/GCF_000001405.40_GRCh38.p14_genomic.fna genome/refseq/
cp genome/refseq/ncbi_package/ncbi_dataset/data/GCF_000001405.40/genomic.gtf \
  genome/refseq/GCF_000001405.40_GRCh38.p14_genomic.gtf

wget -P genome/mouse \
  https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M38/GRCm39.primary_assembly.genome.fa.gz \
  https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M38/gencode.vM38.primary_assembly.basic.annotation.gtf.gz
gzip -d genome/mouse/*.gz
```

If a provider changes transport endpoints, use the linked release page to obtain the
same named release artifact and verify its provider checksum.

## Output contract

Every bundle directory contains:

```text
<bundles_root>/<ref_id>/<sr|ont_cdna|ont_drna|pacbio>/<sample_id>/
  align/aln.sorted.bam
  align/aln.sorted.bam.bai
  stringtie.gtf
  isoquant.gtf | scallop2.gtf
  stringtie.stringtie.gtf.tmap
  isoquant.isoquant.gtf.tmap | scallop2.scallop2.gtf.tmap
  bundle_manifest.yaml
```

The human matrix code depends on the exact reference folder names
`GRCh38_gencode49`, `GRCh38_refseq_p14`, and `GRCh38_ensembl115`, and on these
canonical training sample IDs:

| Modality | Training sample |
|---|---|
| short read | SRR307903 |
| cDNA | ENCFF023EXJ |
| dRNA | NA12878-DirectRNA_All_Guppy_4.2.2 |
| PacBio | ENCFF450VAU |

## Integrity and provenance

Keep a checksum manifest for downloaded FASTQs and references. Also record source URLs,
download dates, decompression/renaming operations, and any provider-issued checksums.
Generated `bundle_manifest.yaml` files are useful routing metadata, but the release run
should preserve the external checksum manifest and resolved Conda environments as the
authoritative provenance record.
