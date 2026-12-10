"""Figure captions of the revised manuscript and Additional file 1, in Genome Biology style.

Style: a short title phrase, then full sentences; bold lowercase panel letters without parentheses;
encodings described in prose. Captions are keyed by the figure's \\label and replace the existing
\\caption text (a short optional title in \\caption[...] is kept). Used by make_revised_main.py and
make_revised_suppl.py.
"""
import re

HT = r"\textit{Human-Test}"

BARS = (r"Blue bars show StringTie assemblies, and orange bars show IsoQuant (long reads) or Scallop2 (short reads) "
        r"assemblies. For each assembler, the hatched bar shows the abundance-based baseline, and the light and dark "
        r"solid bars show Telos-RF and Telos-XGB, respectively.")
ROWS = r"The rows show the AuPR for TSS (top), TES (middle), and transcript (bottom) scoring"


# The precision--recall figures (fig:lr-tss, fig:lr-tes, fig:sr-tss, fig:sr-tes, fig:lr-tr, fig:sr-tr) keep
# their existing captions.

MAIN = {
    "fig:splicing": r"Alternative TSSs and TESs. In this example, a gene has two TSSs and two TESs, marked with dashed "
                    r"red lines.",
    "fig:1": r"Overview of the Telos pipeline.",
    "fig:overlap": (rf"Agreement between assemblers on TSSs and TESs. Each bar shows the Jaccard similarity between the sites reported by "
                    rf"StringTie and by IsoQuant or Scallop2 for each {HT} dataset, for TSSs (top) and TESs (bottom). "
                    r"Grey bars show all candidate sites (baseline), and orange and blue bars show the sites retained "
                    r"after removing those that Telos-RF and Telos-XGB, respectively, classify as false positives. "
                    r"Dashed vertical lines separate sequencing technologies. Two sites are considered the same if "
                    r"they lie within $\pm50$~nt of each other."),
    "fig:mouse": (rf"Performance on another species and on primary tissues without retraining. {ROWS} on "
                  r"\textbf{a} the \textit{Mouse-Test} cohort, evaluated against the GENCODE mouse annotation, and "
                  r"\textbf{b} the \textit{Tissue-Test} cohort, evaluated against GENCODE. All models were trained on "
                  r"\textit{Human-Train} data only. The datasets are, in \textbf{a}, PacBio ENCFF874VSI, ONT cDNA "
                  r"ENCFF683TBO, ONT dRNA ENCFF765AEC, and short reads ENCSR982PLD, and in \textbf{b}, PacBio "
                  r"ENCFF185VYD (heart), ONT cDNA SRR31255649 (kidney), ONT dRNA SRR36400176 (brain), and short reads "
                  rf"ENCSR321PGV (skin). {BARS}"),
    "fig:xanno": (rf"Cross-annotation performance of Telos. {ROWS} on each {HT} dataset, grouped by sequencing "
                  r"technology, for models trained on GENCODE labels and evaluated against RefSeq without retraining. "
                  rf"{BARS} The other five pairings of training and evaluation annotations are shown in Additional "
                  r"file~1: Figs.~S5--S9."),
    "fig:novel": (r"Performance on sites and transcripts absent from the training annotation. \textbf{a} In the RefSeq-novel "
                  r"evaluation, models trained on RefSeq labels are evaluated only on sites and transcripts absent "
                  r"from RefSeq, with GENCODE as the ground truth. \textbf{b} In the augmented-GENCODE evaluation, "
                  r"novel sites and transcripts that both assemblers recover independently are added to GENCODE and "
                  rf"count as correct. The rows show the AuPR for TSS, TES, and transcript scoring on each {HT} dataset, grouped by sequencing "
                  rf"technology. {BARS}"),
    "fig:feature_figure": (r"Example of feature extraction around a candidate TSS. The dashed blue line marks the "
                           r"candidate TSS, and features are extracted from a context window of 100~nt on each side. "
                           r"The top panel shows read coverage, and the bottom panel shows alignments of multi-exon "
                           r"reads, with first and second exons in light and dark orange. Black circles and triangles "
                           r"mark read starts and read ends, respectively, and light blue marks soft clips. In this "
                           r"window, six reads start, one read ends, and three reads have a soft clip."),
}

SUPPL = {
    "fig:gencode-bars": (rf"Per-dataset AuPR on the {HT} cohort. {ROWS} on each dataset, grouped by sequencing "
                        rf"technology, with models trained and evaluated on GENCODE. {BARS}"),
    "fig:window_sweep": (rf"Robustness of Telos to the feature-extraction window size. Each panel shows the AuPR on "
                         rf"the {HT} cohort as the half-window size around each candidate site varies from $\pm25$ "
                         r"to $\pm200$~nt. Rows show TSS, TES, and "
                         r"transcript scoring, and columns show sequencing technologies (PacBio, ONT cDNA, ONT dRNA, "
                         r"and Illumina short reads). Grey triangles, orange circles, and blue squares show the "
                         r"abundance-based baseline, Telos-RF, and Telos-XGB, respectively."),
    "fig:fi-rf": (r"Most important Stage~I features of Telos-RF. The bars show the mean normalized importance of the ten most important "
                  r"features for TSS (left) and TES (right) classification, for each sequencing technology (rows). "
                  r"Bar colors indicate the feature category: read alignment, soft clip, nucleotide composition, "
                  r"3-mer statistics, or 3-mer counts."),
    "fig:fi-xgb": r"Most important Stage~I features of Telos-XGB. Layout and colors are as in Fig.~\ref{fig:fi-rf}.",
}
_PAIRS = (("ensembl", "gencode", "Ensembl", "GENCODE"), ("ensembl", "refseq", "Ensembl", "RefSeq"),
          ("gencode", "ensembl", "GENCODE", "Ensembl"), ("refseq", "gencode", "RefSeq", "GENCODE"),
          ("refseq", "ensembl", "RefSeq", "Ensembl"))
for k, (a, b, A, B) in enumerate(_PAIRS):
    SUPPL[f"fig:xanno-{a}-{b}"] = (
        rf"Cross-annotation performance of Telos with models trained on {A} labels and evaluated against {B}. "
        rf"{ROWS} on each {HT} dataset, grouped by sequencing technology. "
        + (BARS if k == 0 else r"Colors and shading are as in Fig.~\ref{fig:xanno-ensembl-gencode}."))


def apply(tex: str, captions: dict[str, str]) -> str:
    """Replace the caption text of each labeled figure (the caption precedes its \\label in the figure)."""
    for label, text in captions.items():
        k = tex.index("\\label{" + label + "}")
        start = tex.rfind("\\begin{figure", 0, k)
        m = re.search(r"\\caption(\[[^\]]*\])?\{", tex[start:k])
        assert m, f"no caption before {label}"
        i = start + m.end()
        j, depth = i, 1
        while depth:
            depth += {"{": 1, "}": -1}.get(tex[j], 0)
            j += 1
        tex = tex[:i] + text + tex[j - 1:]
    return tex
