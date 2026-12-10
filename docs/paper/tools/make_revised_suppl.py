"""Build telos-suppl-revised.tex (Additional file 1) from telos-suppl.tex and telos.tex.

New order follows first citation in the main text:
  Note 1  Datasets                         Table S1   (moved from main Table 1)
  Note 2  Per-dataset AuPR vs GENCODE      Fig. S1    (moved from main Figs 7, 8, 12; merged)
  Note 3  Window-size robustness           Fig. S2    (was Suppl. Fig. 3)
  Note 4  Stage I feature importance       Figs S3-S4 (were Suppl. Figs 1-2)
  Note 5  Cross-annotation pairings        Figs S5-S9 (were Suppl. Figs 4-13; merged per pairing)
  Note 6  Exact commands                   (new, reviewer 2)
  Note 7  Features and hyperparameters     Tables S2-S4 (Suppl. Table 1, main Table 2, Suppl. Table 2)
Run from docs/paper:  python tools/make_revised_suppl.py
"""
from pathlib import Path

import captions

sup = Path("telos-suppl.tex").read_text()
main = Path("telos.tex").read_text()


def block(text, start, end):
    i = text.index(start)
    j = text.index(end, i) + len(end)
    return text[i:j]


def us(t):
    for a, b in [("characterise", "characterize"), ("normalised", "normalized"), ("prioritised", "prioritized"),
                 ("centred", "centered"), ("generalises", "generalizes"), ("colour", "color")]:
        t = t.replace(a, b)
    return t


preamble = sup[: sup.index("\\begin{document}")]
preamble = preamble.replace(
    "\\title{Supplementary Materials for\\\\\n``Boosting Transcript Assembly via Delineating Transcript Start and End Sites''}",
    "\\title{Additional file 1\\\\[4pt]\\large Supplementary information for\\\\\n``Telos improves transcript assembly by delineating transcript start and end sites''}")
assert "Additional file 1" in preamble
preamble = preamble.replace("\\begin{document}", "")
# Supplementary figure files live in suppl-figures/ (next to suppl.tex).
preamble = preamble.replace("\\usepackage{graphicx}\n", "\\usepackage{graphicx}\n\\graphicspath{{suppl-figures/}}\n", 1)
assert "\\graphicspath{{suppl-figures/}}" in preamble

head = r"""\begin{document}

\renewcommand{\contentsname}{List of Supplementary Notes}

\captionsetup[figure]{name={\bf Fig.}}
\captionsetup[table]{name={\bf Table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\listfigurename}{List of Supplementary Figures}
\renewcommand{\listtablename}{List of Supplementary Tables}

\def\lenx{0.6em}
\def\leny{1.6em}
\cftsetindents{subsection}{\lenx}{\leny}
\cftsetindents{figure}{\lenx}{\leny}
\cftsetindents{table}{\lenx}{\leny}

\maketitle

\tableofcontents
\listoffigures
\listoftables

\clearpage\newpage
"""


def note(n, title):
    return (f"\n%%{'=' * 70}%%\n\\section*{{Supplementary Note~{n}: {title}}}\n"
            f"\\addcontentsline{{toc}}{{subsection}}{{\\makebox[\\leny][l]{{{n}}}{title}}}\n\n")


LEGEND = ("Blue bars: StringTie assemblies; orange bars: IsoQuant (long reads) or Scallop2 (short reads) assemblies, in the same colors as the precision-recall curves. "
          "Dark hatched bars show the abundance-based baseline; lighter and darker solid bars show Telos-RF and Telos-XGB, respectively. "
          "Datasets are grouped by sequencing technology.")

# ---- Note 1: datasets (main Table 1)
dataset_table = block(main, "\\begin{table}[t]\n\\centering\n\\caption{Datasets used for training", "\\end{tabular}\n\\end{table}")
dataset_table = dataset_table.replace("\\begin{table}[t]", "\\begin{table}[htbp]")
n1 = note(1, "Datasets") + ("Table~\\ref{tab:dataset-list} lists the datasets used to train and evaluate Telos, with their "
                             "accession numbers, samples, and sequencing platforms.\n\n" + dataset_table + "\n\n\\clearpage\\newpage\n")

# ---- Note 2: per-dataset AuPR against GENCODE (main Figs 7, 8, 12)
n2 = note(2, "Per-dataset AuPR on the Human-Test cohort") + (
    "Fig.~\\ref{fig:gencode-bars} shows the per-dataset AuPR of Stage~I TSS and TES classification and of transcript-level "
    "scoring on the \\textit{Human-Test} cohort, with GENCODE as the ground truth. The corresponding precision--recall "
    "curves are shown in the main text.\n\n"
    "\\begin{figure}[htbp]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{figS1-gencode.pdf}\n"
    "    \\caption[Per-dataset AuPR on the Human-Test cohort (GENCODE)]{AuPR for TSS prediction (top row), TES prediction "
    "(middle row), and transcript-level scoring (bottom row) across the \\textit{Human-Test} datasets, with models "
    "trained and evaluated on GENCODE. " + LEGEND + "}\n    \\label{fig:gencode-bars}\n\\end{figure}\n\n\\clearpage\\newpage\n")

# ---- Note 3: window size (old Note 2)
win = block(sup, "Stage~I features are extracted from a fixed-width window", "\\label{fig:window_sweep}\n\\end{figure}")
win = us(win).replace("(Supplementary Figure~\\ref{fig:window_sweep})", "(Fig.~\\ref{fig:window_sweep})")
win = win.replace("Within each panel, blue, orange, and green lines denote the\n    abundance-based baseline, Telos-RF, and Telos-XGB, respectively.",
                  "Within each panel, grey, orange, and blue lines denote the\n    abundance-based baseline, Telos-RF, and Telos-XGB, respectively.")
assert "grey, orange, and blue" in win
n3 = note(3, "Robustness to the feature-extraction window size") + win + "\n\n\\clearpage\\newpage\n"

# ---- Note 4: feature importance (old Note 1)
fi = block(sup, "To characterise which signal categories drive Stage~I classification", "\\label{fig:fi-xgb}\n\\end{figure}")
fi = us(fi)
fi = fi.replace("Supplementary Figures~\\ref{fig:fi-rf}\nand~\\ref{fig:fi-xgb}", "Figs.~\\ref{fig:fi-rf}\nand~\\ref{fig:fi-xgb}")
fi = fi.replace("(Supplementary Figure~\\ref{fig:window_sweep})", "(Fig.~\\ref{fig:window_sweep})")
fi = fi.replace("Supplementary Figure~\\ref{fig:fi-rf}.", "Fig.~\\ref{fig:fi-rf}.")
assert "Supplementary Figure" not in fi
n4 = note(4, "Feature importance for Stage~I models") + fi + "\n\n\\clearpage\\newpage\n"

# ---- Note 5: cross-annotation (merged StringTie + IsoQuant/Scallop2 per pairing)
PAIRS = [("ensembl", "gencode", "Ensembl", "GENCODE"), ("ensembl", "refseq", "Ensembl", "RefSeq"),
         ("gencode", "ensembl", "GENCODE", "Ensembl"), ("refseq", "gencode", "RefSeq", "GENCODE"),
         ("refseq", "ensembl", "RefSeq", "Ensembl")]
n5 = note(5, "Cross-annotation evaluation") + (
    "To assess whether Telos generalizes across reference annotations, we evaluated all six pairwise combinations of "
    "training and testing annotations among GENCODE, RefSeq, and Ensembl, with the annotation used for training differing "
    "from that used for evaluation. The GENCODE-trained, RefSeq-evaluated combination is reported in the main manuscript; "
    "the remaining five pairings are provided here (Figs.~\\ref{fig:xanno-ensembl-gencode}--\\ref{fig:xanno-refseq-ensembl}). "
    "Each figure shows StringTie and the alternative assembler (IsoQuant for long reads, Scallop2 for short reads) side by "
    "side for every test dataset.\n\n")
for k, (a, b, A, B) in enumerate(PAIRS):
    cap = (f"Cross-annotation performance of Telos on the \\textit{{Human-Test}} cohort, with models trained on "
           f"{A}-derived labels and evaluated against {B} annotations. Rows show AuPR at the TSS, TES, and transcript level. "
           + (LEGEND if k == 0 else "Colors and hatching as in Fig.~\\ref{fig:xanno-ensembl-gencode}."))
    n5 += (f"\\begin{{figure}}[htbp]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{{figS-xanno-{a}_to_{b}.pdf}}\n"
           f"    \\caption[Cross-annotation: {A}$\\to${B}]{{{cap}}}\n    \\label{{fig:xanno-{a}-{b}}}\n\\end{{figure}}\n\n")
n5 += "\\clearpage\\newpage\n"

# ---- Note 6: exact commands (reviewer 2, comment 1)
n6 = note(6, "Exact commands for alignment, assembly, training, and evaluation") + r"""The commands below are those used to generate the results in the main text. They are implemented in the Snakemake workflow and experiment drivers of the reproduction repository (Telos-test), which also lists the tool versions. \texttt{\$T} is the number of threads.

\textbf{Alignment} (minimap2 2.20, HISAT2 2.2.0, SAMtools 1.10).
\begin{verbatim}
# ONT cDNA
minimap2 -ax splice -t $T genome.fa reads.fq | samtools sort --threads $T -o aln.bam -
# ONT direct RNA
minimap2 -ax splice -uf -k14 -t $T genome.fa reads.fq | samtools sort --threads $T -o aln.bam -
# PacBio Iso-Seq
minimap2 -ax splice:hq -t $T genome.fa reads.fq | samtools sort --threads $T -o aln.bam -
# Illumina (paired-end)
hisat2 -x genome_index -p $T -1 R1.fq -2 R2.fq --dta --rna-strandness RF \
  | samtools sort --threads $T -o aln.bam -
samtools index aln.bam
\end{verbatim}
The genome is the GENCODE \texttt{GRCh38.primary\_assembly} sequence for human and \texttt{GRCm39.primary\_assembly} for mouse.

\textbf{Assembly} (default parameters; no reference annotation supplied).
\begin{verbatim}
stringtie -p $T -L -o stringtie.gtf aln.bam                      # long reads (StringTie 3.0.3)
stringtie -p $T -o stringtie.gtf aln.bam                         # short reads
isoquant.py --threads $T --reference genome.fa --bam aln.bam \
  --data_type nanopore -o isoquant_out                           # IsoQuant 3.6.3; pacbio for PacBio
scallop2 -i aln.bam -o scallop2.gtf                              # Scallop2 1.1.2
\end{verbatim}
For IsoQuant, the transcript models in \texttt{OUT.transcript\_models.gtf} are used, and the TPM values from \texttt{OUT.transcript\_model\_tpm.tsv} are written into the \texttt{cov} attribute of each transcript, so that the IsoQuant baseline ranks transcripts by TPM. StringTie and Scallop2 baselines rank transcripts by the coverage reported by the assembler.

\textbf{Labels} (gffcompare 0.12.10). Each assembly is compared with the reference annotation (restricted to transcript and exon records); transcripts with class code ``='' in the \texttt{.tmap} file are positives:
\begin{verbatim}
gffcompare -r annotation.gtf -o asm asm.gtf
\end{verbatim}
A candidate TSS or TES is labeled positive if it lies within $\pm50$~nt of an annotated TSS or TES.

\textbf{Training and prediction} (Telos v2.0.0). One model is trained per sequencing technology on the \textit{Human-Train} dataset, with the StringTie and second-assembler assemblies pooled and chromosomes 1--10 used for training. A new sample is scored with
\begin{verbatim}
telos predict --bam aln.bam --gtf asm.gtf --model-dir models/ \
  --config config.yaml --outdir out/ --backend both
\end{verbatim}
and the complete benchmark grid (training, prediction on every test dataset, and site- and transcript-level evaluation) is run with
\begin{verbatim}
telos-repro run cross_annotation_repro   # Telos-test; writes reports/benchmark_summary.csv
\end{verbatim}

\textbf{Site-level evaluation.} For each candidate TSS or TES on the evaluation chromosomes (all sequences except chromosomes 1--10), AuPR is the average precision (scikit-learn) of the Stage~I probabilities. The baseline scores each site by the mean abundance of the assembled transcripts that contribute it.

\textbf{Transcript-level evaluation (post-filtering and precision--recall).}
\begin{enumerate}
\item The assembly and the reference annotation are both restricted to the evaluation chromosomes (\texttt{gtfformat filter-chrom}), and transcripts without a strand are removed.
\item The Telos transcript probability is written into the coverage attribute of each transcript (\texttt{gtfformat update-transcript-cov}); the baseline keeps the assembler's coverage or TPM.
\item The scored assembly is compared with the restricted reference using \texttt{gffcompare -r ref.gtf}.
\item The score threshold is swept (\texttt{gtfcuff roc}). At each threshold, recall is the number of distinct reference transcripts matched with class code ``='' divided by the number of multi-exon reference transcripts, and precision is the matched count divided by the number of assembled transcripts above the threshold. AuPR is the area under the resulting curve.
\end{enumerate}
\texttt{gtfformat} and \texttt{gtfcuff} are from rnaseqtools (\url{https://github.com/Kingsford-Group/rnaseqtools}); the reproduction repository includes equivalent Python implementations.

\clearpage\newpage
"""

# ---- Note 7: features (old Note 4) + hyperparameters (main Table 2)
feat = block(sup, "\\begin{longtable}{p{0.13\\textwidth}p{0.3\\textwidth}p{0.50\\textwidth}}", "\\label{tab:features}\n    \\end{longtable}")
tfeat = block(sup, "\\begin{longtable}{>{}p{0.3\\textwidth}p{0.65\\textwidth}}", "\\label{tab:transcript_features}\n    \\end{longtable}")
hyp = block(main, "\\begin{table}[!t]\n\\centering\n\\caption{Hyperparameter settings", "\\end{tabular}\n\\end{table}")
hyp = hyp.replace("\\begin{table}[!t]", "\\begin{table}[htbp]").replace("(Random Forest, XGBoost)", "(random forest, XGBoost)")
n7 = note(7, "Features used by Telos and model hyperparameters") + (
    "Table~\\ref{tab:features} lists the site-level features used in Stage~I, Table~\\ref{tab:hyperparams} the model "
    "hyperparameters, and Table~\\ref{tab:transcript_features} the transcript-level features used in Stage~II.\n\n"
    + feat + "\n\n" + hyp + "\n\n" + tfeat + "\n")

tail = "\n\\clearpage\n\\bibliographystyle{plain}\n\\bibliography{ref}\n\n\\end{document}\n"
out = preamble + head + n1 + n2 + n3 + n4 + n5 + n6 + n7 + tail
out = captions.apply(out, captions.SUPPL)
Path("telos-suppl-revised.tex").write_text(out)
print("wrote telos-suppl-revised.tex", len(out))
