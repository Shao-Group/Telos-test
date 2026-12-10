"""Apply the round-2 revision to telos.tex -> telos-revised.tex (exact-match replacements, each asserted).

Run from docs/paper:  python tools/make_revised_main.py
"""
import re
from pathlib import Path

import captions

SRC, DST = Path("telos.tex"), Path("telos-revised.tex")
s = SRC.read_text()


def rep(old, new, count=1):
    """Replace exactly `count` occurrences (count=0: all, at least one)."""
    global s
    n = s.count(old)
    assert n >= 1 and (count == 0 or n == count), f"{n} occurrences of: {old[:80]!r}"
    s = s.replace(old, new)


def cut(start, end):
    """Delete from the line containing `start` up to and including `end`."""
    global s
    i = s.index(start)
    i = s.rfind("\n", 0, i) + 1
    j = s.index(end, i) + len(end)
    s = s[:i] + s[j:]


# ---------------------------------------------------------------- E14: line and section numbers
rep("\\usepackage{lineno}\n\\linenumbers", "% \\usepackage{lineno}\n% \\linenumbers\n\\setcounter{secnumdepth}{0}")

# ---------------------------------------------------------------- E7: title and abstract (editor's versions)
rep("\\title[Boosting Transcript Assembly via Delineating Transcript Start and End Sites]{Boosting Transcript Assembly via Delineating Transcript Start and End Sites}",
    "\\title[Telos improves transcript assembly by delineating transcript start and end sites]{Telos improves transcript assembly by delineating transcript start and end sites}")
i = s.index("\\abstract{Transcript assembly remains")
j = s.index("studies.}", i) + len("studies.}")
s = s[:i] + ("\\abstract{Incomplete resolution of transcript start and end sites limits transcript assembly accuracy. "
             "Telos addresses this problem using a two-stage machine-learning framework that first scores candidate transcript "
             "boundaries and then integrates these predictions with abundance and structural features to rank assembled "
             "transcripts. Designed to complement existing assemblers, Telos is applicable across sequencing technologies. "
             "Benchmarking with ONT cDNA, direct RNA, PacBio, and Illumina RNA-seq datasets shows consistent performance "
             "improvements, with additional analyses supporting cross-species applicability. Telos demonstrates that explicit "
             "modeling of transcript boundaries can improve transcript reconstruction and provides a flexible framework for "
             "transcriptome analysis.}") + s[j:]

# ---------------------------------------------------------------- E18: section names
rep("\\section{Introduction}\\label{sec1}", "\\section{Background}\\label{sec1}")
rep("\\section{Conclusion}\n", "\\section{Conclusions}\n")

# ---------------------------------------------------------------- E13: sentence-case headings
for a, b in [
    ("\\subsection{Scoring TSS and TES Sites}", "\\subsection{Scoring TSS and TES sites}"),
    ("\\subsection{Scoring Transcripts}", "\\subsection{Scoring transcripts}"),
    ("\\subsection{Cross-species Evaluation on Mouse Datasets}", "\\subsection{Cross-species evaluation on mouse datasets}"),
    ("\\subsection{Generalization to Primary Tissue Datasets}", "\\subsection{Generalization to primary tissue datasets}"),
    ("\\subsection{Cross-annotation Evaluation}", "\\subsection{Cross-annotation evaluation}"),
    ("\\subsection{Generalization and Preservation of Novel Transcripts}", "\\subsection{Generalization and preservation of novel transcripts}"),
    ("\\subsection{Transcript Assembly from RNA-seq Alignments}", "\\subsection{Transcript assembly from RNA-seq alignments}"),
    ("\\subsection{Stage I: TSS and TES Scoring}", "\\subsection{Stage I: TSS and TES scoring}"),
    ("\\subsection{Stage II: Transcript-Level Scoring}", "\\subsection{Stage II: transcript-level scoring}"),
    ("{\\bf Feature Extraction from Aligned Reads.}", "{\\bf Feature extraction from aligned reads.}"),
    ("{\\bf Model Training and Evaluation.}", "{\\bf Model training and evaluation.}"),
    ("{\\bf Feature Construction.}", "{\\bf Feature construction.}"),
    ("{\\bf Models for Scoring Transcripts.}", "{\\bf Models for scoring transcripts.}"),
]:
    rep(a, b)
rep("{\\bf Label Assignment.}", "{\\bf Label assignment.}", count=2)

# ---------------------------------------------------------------- E14: numeric section cross-references -> names
NAMES = {"sec:datasets": "Datasets", "sec:annotation": "Annotations", "sec:tss_tes_scoring": "Scoring TSS and TES sites",
         "sec:transcript_scoring": "Scoring transcripts", "sec:cross_annotation": "Cross-annotation evaluation",
         "sec:novel_transcripts": "Generalization and preservation of novel transcripts"}
# \nameref (hyperref, loaded by sn-jnl) prints the section title, so the text follows any retitling.
# NAMES documents the expected titles; they are checked against the \label targets below.
for lab, name in NAMES.items():
    s = re.sub(r"\(Section~\\ref\{" + lab + r"\}\)", "(see ``\\\\nameref{" + lab + "}'')", s)
    s = re.sub(r"\(see Section~\\ref\{" + lab + r"\}\)", "(see ``\\\\nameref{" + lab + "}'')", s)
    s = re.sub(r"Section~\\ref\{" + lab + r"\}", "the ``\\\\nameref{" + lab + "}'' section", s)
assert "Section~\\ref{sec:" not in s
rep("described in Section\n\\ref{sub:stage2-fe}. \\ref{sub:stage2-fe}.", "described above.")

# ---------------------------------------------------------------- E12: abbreviations and terminology
rep("from the transcription start site (TSS) to the transcription end site (TES).",
    "from the transcription start site to the transcription end site; the corresponding ends of a transcript are referred to here as the transcript start site (TSS) and transcript end site (TES).")
rep("candidate transcription start sites (TSSs) and transcription end sites (TESs),", "candidate TSSs and TESs,")
rep("correct when it fell within $\\pm50$~nt of an annotated transcription start\nor end site, respectively;",
    "correct when it fell within $\\pm50$~nt of an annotated TSS\nor TES, respectively;")
rep("Large-scale analysis such as FANTOM~CAGE~\\cite{Noguchi2017}", "Large-scale analysis such as FANTOM cap analysis of gene expression (CAGE)~\\cite{Noguchi2017}")
rep("There are specialized sequencing techniques such as CAGE~\\cite{CAGE},", "There are specialized sequencing techniques such as CAGE~\\cite{CAGE},")
rep("the genomic coordinates~(w.r.t. to the reference genome) of its exons,", "the genomic coordinates~(with respect to the reference genome) of its exons,")
rep("selected to represent the major sequencing modalities considered in this study: ONT direct RNA (dRNA) sequencing from NA12878, ONT cDNA sequencing from WTC11, PacBio Iso-Seq sequencing from GM12878,",
    "selected to represent the major sequencing modalities considered in this study: Oxford Nanopore Technologies (ONT) direct RNA (dRNA) sequencing from NA12878, ONT cDNA sequencing from WTC11, Pacific Biosciences (PacBio) Iso-Seq sequencing from GM12878,")
rep("Abundance\n(coverage/TPM) ranking", "Abundance\n(coverage or transcripts per million, TPM) ranking")
rep("consensus high-confidence transcript sets such as MANE~\\cite{MANE}", "consensus high-confidence transcript sets such as Matched Annotation from NCBI and EMBL-EBI (MANE)~\\cite{MANE}")
rep("Telos demonstrates that explicitly modelling transcription start and end sites", "Telos demonstrates that explicitly modeling transcript start and end sites")

# ---------------------------------------------------------------- E13: capitalization
rep("RNA Polymerase II %performs", "RNA polymerase II %performs")
rep("namely Random Forest (Telos-RF) or", "namely random forest (Telos-RF) or")
rep("we computed feature importance from the Random Forest\nmodel", "we computed feature importance from the random forest\nmodel")
rep("choice of Stage~I classifier (Random Forest\nvs.\\ XGBoost)", "choice of Stage~I classifier (random forest\nvs.\\ XGBoost)")
rep("ensemble-based classifiers: Random Forest (Telos-RF) and XGBoost (Telos-XGB).\nThe Random Forest model uses",
    "ensemble-based classifiers: random forest (Telos-RF) and XGBoost (Telos-XGB).\nThe random forest model uses")
rep("for Random Forest and\n\\texttt{xgboost}", "for random forest and\n\\texttt{xgboost}")

# ---------------------------------------------------------------- E11: American spelling (body text only)
for a, b in [("generalisability", "generalizability"), ("generalises", "generalizes"), ("generalise", "generalize"),
             ("generalisation", "generalization"), ("summarised", "summarized"), ("characterised", "characterized"),
             ("characterise", "characterize"), ("recognises", "recognizes"), ("prioritised", "prioritized"),
             ("penalise", "penalize"), ("memorised", "memorized"), ("immortalised", "immortalized"),
             ("normalised", "normalized"), ("emphasises", "emphasizes"), ("modelling", "modeling"),
             ("labelled", "labeled"), ("centred", "centered"), ("uncatalogued", "uncataloged"),
             ("catalogues", "catalogs"), ("catalogue", "catalog"), ("artefacts", "artifacts"), ("harbour", "harbor")]:
    s = s.replace(a, b)

# ---------------------------------------------------------------- typos
rep("used a simple greedy\nstrategy, that only considers TSS and TES", "use a simple greedy\nstrategy that considers only TSS and TES")
rep("but likewise to CAGE and QuantSeq,\nit neglected connectivity", "but like CAGE and QuantSeq,\nit neglects connectivity")
rep("cross annotaion training/evaluation", "cross-annotation training/evaluation")
rep("(8.4--12.9\\%).. Improvements", "(8.4--12.9\\%). Improvements")
rep("StringTie assembled transcripts demonstrated more improvements compared IsoQuant.", "StringTie-assembled transcripts improved more than IsoQuant assemblies.")
rep("Given any assembled assembly and", "Given any assembly and")
rep("fell within $\\pm50$~bp of each other.", "fell within $\\pm50$~nt of each other.")
rep("Bars are grouped by sequencing platform .}", "Bars are grouped by sequencing platform.}")

# ---------------------------------------------------------------- E17: tables -> Additional file 1
cut("\\begin{table}[t]\n\\centering\n\\caption{Datasets used for training", "\\end{tabular}\n\\end{table}")
rep("sequencing modalities~(Table~\\ref{tab:dataset-list}).", "sequencing modalities~(Additional file~1: Table~S1).")
cut("\\begin{table}[!t]\n\\centering\n\\caption{Hyperparameter settings", "\\end{tabular}\n\\end{table}")
rep("three models are summarized in Table~\\ref{tab:hyperparams}.", "three models are summarized in Additional file~1: Table~S3.")
rep("The complete model hyperparameter settings are reported in Table~\\ref{tab:hyperparams}.", "The complete model hyperparameter settings are reported in Additional file~1: Table~S3.")

# ---------------------------------------------------------------- R1.4 / R2.3 / E15-17: figures
# GENCODE per-dataset AuPR bars (old Figs 7, 8, 12) -> Additional file 1: Fig. S1
cut("\\begin{figure}[h]\n    \\centering\n    \\includegraphics[width=\\linewidth]{tss-bars.pdf}", "\\label{fig:stage1_barplot_tes}\n\\end{figure}")
rep("we summarized results as barplots in Figures~\\ref{fig:stage1_barplot_tss} and \\ref{fig:stage1_barplot_tes}.",
    "we summarized results as bar plots in Additional file~1: Fig.~S1.")
cut("\\begin{figure}[htb]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{tr-bars.pdf}", "\\label{fig:aupr}\n\\end{figure}")
rep("values are summarized in Figure~\\ref{fig:aupr}.", "values are summarized in Additional file~1: Fig.~S1.")
rep("(the TSS and TES rows of Supplementary~Figure~3).", "(the TSS and TES rows of Additional file~1: Fig.~S2).")
rep("(Supplementary~Figures~1~and~2).", "(Additional file~1: Figs~S3 and~S4).")
rep("(the transcript-level row of Supplementary~Figure~3).", "(the transcript-level row of Additional file~1: Fig.~S2).")
rep("$\\pm25$ to $\\pm200$~nt (Supplementary~Figure~3);", "$\\pm25$ to $\\pm200$~nt (Additional file~1: Fig.~S2);")
rep("An overview of all site-level features is provided in Supplementary~Table~1.", "An overview of all site-level features is provided in Additional file~1: Table~S2.")
rep("The Stage~I site-level features are listed in Supplementary~Table~1, and the derived transcript-level features are listed in Supplementary~Table~2.",
    "The Stage~I site-level features are listed in Additional file~1: Table~S2, and the derived transcript-level features are listed in Additional file~1: Table~S4.")

# Jaccard (recolored) and feature-extraction (recolored) captions
rep("Blue bars indicate baseline (unfiltered) concordance; the additional\n    bars show concordance",
    "Grey bars indicate baseline (unfiltered) concordance; the orange (Telos-RF) and blue (Telos-XGB)\n    bars show concordance")
rep("second exons are marked in yellow and orange. (Soft)-clips are marked in green.",
    "second exons are marked in light and dark orange. Read starts and ends are marked by black circles and triangles, and (soft) clips are marked in light blue.")
rep("dotted blue line marks a putative TSS.", "dashed blue line marks a putative TSS.")

NEW_LEGEND = ("Blue bars: StringTie assemblies; orange bars: IsoQuant (long reads) or Scallop2 (short reads) assemblies, in the same colors as the precision-recall curves. "
              "Dark hatched bars show the abundance-based baseline; lighter and darker solid bars show Telos-RF and Telos-XGB, respectively.")

# Mouse + tissue -> one figure
i = s.index("\\begin{figure}\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{mouse-bars.pdf}")
j = s.index("\\label{fig:mouse}\n\\end{figure}") + len("\\label{fig:mouse}\n\\end{figure}")
s = s[:i] + ("\\begin{figure}\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{fig-mouse-tissue.pdf}\n"
             "    \\caption{Generalization of Telos to an independent species and to primary tissues without retraining. "
             "AuPR for Stage~I TSS prediction (top row), Stage~I TES prediction (middle row), and transcript-level scoring "
             "(bottom row) on \\textbf{(a)} the \\textit{Mouse-Test} cohort, evaluated against GENCODE mouse annotations, and "
             "\\textbf{(b)} the \\textit{Tissue-Test} cohort, evaluated against GENCODE. Models were trained on \\textit{Human-Train} "
             "only; bars are grouped by sequencing platform. "
             "Datasets: (a) PacBio ENCFF874VSI, ONT cDNA ENCFF683TBO, ONT dRNA ENCFF765AEC, short reads ENCSR982PLD; (b) PacBio ENCFF185VYD (heart), ONT cDNA SRR31255649 (kidney), ONT dRNA SRR36400176 (brain), short reads ENCSR321PGV (skin). " + NEW_LEGEND + "}\n    \\label{fig:mouse}\n\\end{figure}") + s[j:]
rep("scoring is shown in Figure~\\ref{fig:mouse}.", "scoring is shown in Figure~\\ref{fig:mouse}a.")
cut("\\begin{figure}[]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{tissue-bars.pdf}", "\\label{fig:tissue}\n\\end{figure}")
rep("transcript-level scoring (Figure~\\ref{fig:tissue}).", "transcript-level scoring (Figure~\\ref{fig:mouse}b).")

# Cross-annotation: two figures -> one, and fix the duplicated opening sentences (citation order)
i = s.index("\\begin{figure}[]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{xanno_stringtie.pdf}")
j = s.index("\\label{fig:xanno_others}\n\\end{figure}") + len("\\label{fig:xanno_others}\n\\end{figure}")
s = s[:i] + ("\\begin{figure}[]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{fig-xanno.pdf}\n"
             "    \\caption{Cross-annotation performance of Telos on the \\textit{Human-Test} cohort. Models were trained on "
             "GENCODE-derived labels and evaluated against RefSeq annotations without retraining. Rows show Stage~I TSS AuPR, "
             "Stage~I TES AuPR, and transcript-level AuPR for all test datasets, grouped by sequencing platform. "
             + NEW_LEGEND + " The remaining five annotation pairings are shown in Additional file~1: Figs~S5--S9.}\n"
             "    \\label{fig:xanno}\n\\end{figure}") + s[j:]
rep("To comprehensively assess Telos with different annotations, we evaluated all six pairwise combinations of training and testing across GENCODE, RefSeq, and Ensembl annotations; the full results are provided in Supplementary~Figures~4--13. Here we present the GENCODE-trained, RefSeq-evaluated pairing as the primary cross-annotation benchmark. We present the GENCODE-trained, RefSeq-evaluated pairing as the primary cross-annotation benchmark in Figures~\\ref{fig:xanno_stringtie} and \\ref{fig:xanno_others}, while the remaining five combinations are provided in Supplementary Figures 4–13.",
    "To comprehensively assess Telos with different annotations, we evaluated all six pairwise combinations of training and testing across GENCODE, RefSeq, and Ensembl annotations. We present the GENCODE-trained, RefSeq-evaluated pairing as the primary cross-annotation benchmark in Figure~\\ref{fig:xanno}, while the remaining five combinations are provided in Additional file~1: Figs~S5--S9.")
rep("""To comprehensively assess Telos with different annotations, we evaluated all six pairwise combinations of training and testing across GENCODE, RefSeq, and Ensembl annotations. We present the GENCODE-trained, RefSeq-evaluated pairing as the primary cross-annotation benchmark in Figure~\\ref{fig:xanno}, while the remaining five combinations are provided in Additional file~1: Figs~S5--S9. We selected the GENCODE-trained, RefSeq-evaluated setting as the primary benchmark because the two resources differ substantially in their curation strategies and transcript model coverage. We trained all Stage~I and Stage~II models using GENCODE-derived labels on the Human-Train chromosomes and evaluated performance on the Human-Test cohort using RefSeq annotations as the ground truth, applying the same $\\pm50$~nt site-level tolerance criterion described in the ``\\nameref{sec:annotation}'' section.""",
    """To test whether Telos depends on the annotation used to label its training data, we evaluated all six pairings of training and evaluation annotations among GENCODE, RefSeq, and Ensembl. Fig.~\\ref{fig:xanno} shows models trained on GENCODE and evaluated against RefSeq. We chose this pairing as the main benchmark because GENCODE and Ensembl share most of their transcript models, whereas RefSeq is curated independently, relies more on experimental evidence than Ensembl/GENCODE, and differs from it most at the level of complete intron chains~\\cite{irtool}. The other five pairings are shown in Additional file~1: Figs~S5--S9. For this benchmark, the Stage~I and Stage~II models trained with GENCODE-derived labels on the \\textit{Human-Train} datasets were evaluated, without retraining, on the \\textit{Human-Test} cohort with RefSeq as the ground truth, using the same $\\pm50$~nt site tolerance (see ``\\nameref{sec:annotation}'').""")

# Novel transcripts: four figures -> one
i = s.index("\\begin{figure}[]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{refseq-novel-stringtie.pdf}")
j = s.index("\\label{fig:novel_aug_other}\n\\end{figure}") + len("\\label{fig:novel_aug_other}\n\\end{figure}")
s = s[:i] + ("\\begin{figure}[]\n    \\centering\n    \\includegraphics[width=0.99\\linewidth]{fig-novel.pdf}\n"
             "    \\caption{Telos ranks sites and transcripts that are missing from the training annotation. "
             "\\textbf{(a)} RefSeq-novel: models trained on RefSeq labels, evaluated only on sites and transcripts absent "
             "from RefSeq, with GENCODE as the ground truth. \\textbf{(b)} Augmented GENCODE: evaluation against GENCODE plus "
             "novel sites and transcripts that both assemblers recover independently, which count as correct. Rows show TSS, TES, and "
             "transcript AuPR for each \\textit{Human-Test} dataset, grouped by platform. Blue: StringTie; orange: IsoQuant "
             "(long reads) or Scallop2 (short reads). Dark hatched bars: baseline; light bars: Telos-RF; full-color bars: "
             "Telos-XGB.}\n    \\label{fig:novel}\n\\end{figure}") + s[j:]
rep("(Figures~\\ref{fig:refseq-novel-stringtie} and~\\ref{fig:refseq-novel-other})", "(Figure~\\ref{fig:novel}a)", count=2)
rep("(Figures~\\ref{fig:novel_aug_stringtie} and~\\ref{fig:novel_aug_other})", "(Figure~\\ref{fig:novel}b)", count=2)

# ---------------------------------------------------------------- R2.1: interpretation of transcript-level values (minimal)
rep("""recall values are generally low across all
methods; nevertheless, the relative recall among methods still provides a
meaningful and fair comparison of their performance.""",
    """recall values are generally low across all
methods; nevertheless, the relative recall among methods still provides a
meaningful and fair comparison of their performance.
Specifically, transcript-level recall is the number of reference
transcripts whose intron chain is exactly matched by an assembled
transcript, divided by the number of all multi-exon reference transcripts
on the evaluation chromosomes, whether or not they are expressed in the
sample. Because precision cannot exceed one, transcript-level AuPR is
bounded by the maximum recall, which equals the sensitivity of the input
assembly; site-level recall, in contrast, is computed over the candidate
sites in the assembly. Transcript-level AuPR values are therefore much
lower than site-level values and should be compared between methods on
the same assembly. Telos re-ranks the assembled transcripts without adding
or removing any, so the maximum recall is identical for Telos and the
baseline. The exact commands used for alignment, assembly, labeling, and
precision--recall evaluation are listed in Additional file~1:
Supplementary Note~6.""")

# ---------------------------------------------------------------- R2.2: GENCODE vs RefSeq (minimal)
rep("""Taken together, these results demonstrate that Telos does not overfit to
GENCODE-specific annotation patterns:""",
    """The choice of reference annotation is known to change the outcome of transcript-level benchmarks, and can even reverse the ranking of assemblers~\\cite{irtool}. Here, changing the evaluation annotation affected the two levels in opposite directions. At the site level,
RefSeq annotates far fewer distinct TSSs and TESs than the GENCODE basic annotation (43,557 vs 107,285 TSSs
and 37,698 vs 89,712 TESs on the evaluation chromosomes). Many candidate sites that are correct under GENCODE
are therefore incorrect under RefSeq, which lowered the baseline AuPR, whereas Telos continued to rank the
annotated sites highly, so its gains over the baseline were larger. At the transcript level, the effect was
reversed: RefSeq contains fewer multi-exon transcripts on the evaluation chromosomes (96,282 vs 116,404), so
the same assembly recovers a larger fraction of them and the baseline AuPR was higher. Because the relative
gain is the absolute gain divided by this higher baseline, it was slightly smaller under RefSeq (e.g. 14.4\\%
vs 16.0\\% for short-read StringTie assemblies), even though the absolute gain was similar or larger.
Taken together, these results demonstrate that Telos does not overfit to
GENCODE-specific annotation patterns:""")
rep("human datasets were labeled against GENCODE release~49 on the GRCh38 primary assembly, and mouse datasets against GENCODE\nrelease~M38 on the GRCm39 primary assembly.",
    "human datasets were labeled against the GENCODE release~49 basic annotation on the GRCh38 primary assembly, and mouse datasets against the GENCODE\nrelease~M38 basic annotation on the GRCm39 primary assembly.")

# ---------------------------------------------------------------- Methods pointer to the commands note
rep("default parameters, and human genomes were the GENCODE\n\\texttt{GRCh38.primary\\_assembly} sequence (mouse: \\texttt{GRCm39.primary\\_assembly}).",
    "default parameters, and human genomes were the GENCODE\n\\texttt{GRCh38.primary\\_assembly} sequence (mouse: \\texttt{GRCm39.primary\\_assembly}). "
    "The exact commands are listed in Additional file~1: Supplementary Note~6 and implemented in the reproduction "
    "repository~\\cite{githubGitHubShaoGroupTelostest,zenodoTelostest}.")

# ---------------------------------------------------------------- E2-E6: availability of data and materials
i = s.index("\\bmhead{Availability of data and materials}")
j = s.index("\\bmhead{Funding}")
s = s[:i] + r"""\bmhead{Availability of data and materials}
All sequencing datasets analyzed in this study are published and publicly available; Additional file~1: Table~S1 lists each dataset with its accession number, sample, and sequencing platform. All but two of the datasets are available from the ENCODE portal~\cite{encodeprojectENCODE}, the NCBI Sequence Read Archive (SRA), or the European Nucleotide Archive (ENA); the remaining two, the NA12878 ONT cDNA and direct RNA datasets~\cite{Workman2019}, are available from the Nanopore WGS Consortium GitHub repository~\cite{githubNA12878RNAmdMaster}. Specifically:
ENCODE portal: ENCFF023EXJ, ENCFF450VAU, ENCFF771DIX, ENCFF155CFF, ENCFF263YFG, ENCFF694DIE, ENCFF563QZR, ENCFF370NFS, ENCFF683TBO, ENCFF765AEC, ENCFF874VSI, ENCSR982PLD, ENCFF185VYD, and ENCSR321PGV~\cite{dataENCODE};
SRA: SRR307903, SRR307911, SRR545695, SRR315334, SRR534307, SRR545723, SRR315323, SRR534319, SRR534291, and SRR387661~\cite{dataSRshort}, SRR31255649~\cite{dataKidney}, and SRR36400176~\cite{dataBrain};
ENA: ERR6053059 and ERR6053079 from the Singapore Nanopore Expression project~\cite{dataSGNex}.
Reference genomes and annotations were GENCODE release~49 (GRCh38) and release~M38 (GRCm39) basic annotations~\cite{gencode}, NCBI RefSeq release GCF\_000001405.40-RS\_2025\_08~\cite{RefSeq}, and Ensembl (GCA\_000001405.29, genebuild 2025-05)~\cite{Dyer2024}.

Telos is freely available on GitHub~\cite{githubGitHubShaoGroupTelos} under the BSD 3-Clause License, an Open Source Initiative-approved license, and the version described here (v2.0.0) is archived at Zenodo~\cite{zenodoTelos}. The code and scripts to reproduce all results and figures are available on GitHub~\cite{githubGitHubShaoGroupTelostest} under the BSD 3-Clause License and are archived at Zenodo~\cite{zenodoTelostest}. The pretrained models for the four sequencing technologies are available at Zenodo~\cite{zenodo_models}.


""" + s[j:]

# ---------------------------------------------------------------- E10: peer review information; E21: additional files
rep("\\bmhead{Acknowledgements}\nNot applicable.\n",
    "\\bmhead{Acknowledgements}\nNot applicable.\n\n"
    "\\bmhead{Peer review information}\nKin Fai Au and Wenjing She were the primary editors of this article and managed its "
    "editorial process and peer review in collaboration with the rest of the editorial team. The peer-review history is "
    "available in the online version of this article.\n\n"
    "\\section*{Additional files}\n"
    "\\noindent\\textbf{Additional file 1} (PDF). \\textbf{Supplementary notes, figures, and tables.} "
    "Supplementary Notes~1--7, Figs.~S1--S9, and Tables~S1--S4. Table~S1 lists the datasets used for training and "
    "evaluation. Fig.~S1 shows the per-dataset AuPR on the \\textit{Human-Test} cohort evaluated against GENCODE, "
    "Fig.~S2 the effect of the feature-extraction window size, Figs.~S3 and~S4 the most important Stage~I features, "
    "and Figs.~S5--S9 the five remaining pairings of training and evaluation annotations. Supplementary Note~6 gives "
    "the exact commands for alignment, assembly, labeling, training, prediction, and evaluation, and Tables~S2--S4 "
    "list the features used by Telos and the model hyperparameters.\n")

s = captions.apply(s, captions.MAIN)

# ---------------------------------------------------------------- house style: "Fig." / "Figs." everywhere
def _fig_style(line):
    m = re.search(r"(?<!\\)%", line)
    code, rest = (line[:m.start()], line[m.start():]) if m else (line, "")
    code = re.sub(r"\bFigures?~\\cref\{([^}]*)\}",
                  lambda m: ("Figs.~" if "," in m.group(1) else "Fig.~") + "\\cref{" + m.group(1) + "}", code)
    code = re.sub(r"\bFigures[~ ]", "Figs.~", code)
    code = re.sub(r"\bFigure[~ ](?=\\ref|\d|S\d)", "Fig.~", code)
    code = re.sub(r"\bFigs~", "Figs.~", code)
    return code + rest


s = "\n".join(_fig_style(l) for l in s.split("\n"))

# \nameref targets: each label must sit right after a (sub)section with the expected title
for lab, name in NAMES.items():
    m = re.search(r"\\(?:sub)*section\*?\{([^}]*)\}\s*\\label\{" + re.escape(lab) + r"\}", s)
    assert m and m.group(1) == name, f"{lab}: {m.group(1) if m else 'no section title before label'}"

DST.write_text(s)
print("wrote", DST, len(s))
