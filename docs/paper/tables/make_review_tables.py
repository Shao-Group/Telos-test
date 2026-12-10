"""Build review-round-2 Tables S2 and S3 from runs/cross_annotation_repro (GENCODE-trained models).

Usage (from the repo root):  PYTHONPATH=src python docs/paper/tables/make_review_tables.py [runs/cross_annotation_repro]
Writes table_S2.tsv/.md and table_S3.tsv/.md next to this script.
"""
import glob, sys
from pathlib import Path
import pandas as pd
from telos_repro.plotting.v1_style_labels import annotate_v1_labels

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/cross_annotation_repro")
OUT = Path(__file__).parent
DT = {"pacbio": "PacBio", "cdna": "ONT cDNA", "drna": "ONT dRNA", "sr": "Illumina"}
ASM = {"stringtie": "StringTie", "isoquant": "IsoQuant", "scallop2": "Scallop2"}
TX_DIV = 10000.0  # gtfcuff transcript AuPR is in percent^2


def summaries(test_anno):
    parts = []
    for f in sorted(glob.glob(str(ROOT / f"*__train_gencode__test_{test_anno}/reports/benchmark_summary.csv"))):
        d = pd.read_csv(f); d["data_type"] = Path(f).parts[-3].split("__")[0]; parts.append(d)
    return pd.concat(parts, ignore_index=True)


def pr_counts(test_anno):
    rows = []
    for f in glob.glob(str(ROOT / f"*__train_gencode__test_{test_anno}/tests/*/reports/pr/transcript_pr_xgb_aupr_summary.csv")):
        b = pd.read_csv(f).set_index("curve").loc["baseline"]
        rows.append({"test_id": Path(f).parts[-4], "n_asm": int(b.n_tmap_rows), "n_match": int(b.n_class_eq),
                     "n_ref": int(b.ref_multi_exon)})
    return pd.DataFrame(rows)


def md(df, path, note):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    path.write_text(note + "\n\n" + "\n".join(lines) + "\n")


# ---------------- Table S2: per assembly ----------------
s = summaries("gencode")
s2 = s[["test_id", "assembler_id", "data_type", "stage2_test_aupr_baseline", "stage2_test_aupr_xgb",
        "transcript_pr_auc_baseline", "transcript_pr_auc_model_xgb"]].copy()
for anno in ("gencode", "refseq"):
    c = pr_counts(anno); c[f"sens_{anno}"] = c.n_match / c.n_ref; c[f"prec_{anno}"] = c.n_match / c.n_asm
    c = c.rename(columns={"n_asm": f"n_asm_{anno}", "n_match": f"n_match_{anno}", "n_ref": f"n_ref_{anno}"})
    s2 = s2.merge(c, on="test_id", how="left")
s2 = annotate_v1_labels(s2)
t2 = pd.DataFrame({
    "Technology": s2.data_type.map(DT), "Dataset": s2.dataset_label, "Assembler": s2.assembler_id.map(ASM),
    "Read depth (M)": "[FILL]",
    "Assembled tx (eval. seqs)": s2.n_asm_gencode,
    "Matched (=) GENCODE": s2.n_match_gencode,
    "Sensitivity GENCODE (%)": (100 * s2.sens_gencode).round(1),
    "Precision GENCODE (%)": (100 * s2.prec_gencode).round(1),
    "Sensitivity RefSeq (%)": (100 * s2.sens_refseq).round(1),
    "Precision RefSeq (%)": (100 * s2.prec_refseq).round(1),
    "Sensitivity GENCODE -R (%)": "[FILL]",
    "Transcript AuPR baseline": (s2.transcript_pr_auc_baseline / TX_DIV).round(4),
    "Transcript AuPR Telos-XGB": (s2.transcript_pr_auc_model_xgb / TX_DIV).round(4),
    "Candidate-level AuPR baseline": s2.stage2_test_aupr_baseline.round(2),
    "Candidate-level AuPR Telos-XGB": s2.stage2_test_aupr_xgb.round(2),
})
t2.to_csv(OUT / "table_S2.tsv", sep="\t", index=False)
n_g, n_r = int(s2.n_ref_gencode.iloc[0]), int(s2.n_ref_refseq.iloc[0])
md(t2, OUT / "table_S2.md",
   f"**Table S2.** Transcript-level sensitivity and precision of the input assemblies (GENCODE-trained models). "
   f"Sensitivity = reference multi-exon transcripts matched exactly (gffcompare '=') / all multi-exon reference transcripts "
   f"on the evaluation sequences (everything except chr1-10): GENCODE v49 basic n = {n_g:,}; RefSeq RS_2025_08 n = {n_r:,}. "
   f"It equals the maximum recall of the transcript PR curve. Precision = matched / assembled transcripts on the evaluation "
   f"sequences (unthresholded). Candidate-level AuPR = Stage II average precision with the assembled candidates as the "
   f"recall denominator. RefSeq columns use the RefSeq-genome alignments/assemblies, so assembly sizes differ slightly.")

# ---------------- Table S3: GENCODE vs RefSeq evaluation ----------------
METRICS = {"TSS": ("stage1_test_aupr_tss_baseline", "stage1_test_aupr_tss_xgb", 1.0),
           "TES": ("stage1_test_aupr_tes_baseline", "stage1_test_aupr_tes_xgb", 1.0),
           "Transcript": ("transcript_pr_auc_baseline", "transcript_pr_auc_model_xgb", TX_DIV)}
both = []
for anno in ("gencode", "refseq"):
    d = summaries(anno); d["anno"] = anno; both.append(d)
d = pd.concat(both)
rows = []
for (dt, asm), g in d.groupby(["data_type", "assembler_id"]):
    r = {"Technology": DT[dt], "Assembler": ASM[asm], "n": g[g.anno == "gencode"].shape[0]}
    for m, (bc, xc, div) in METRICS.items():
        for anno, lab in (("gencode", "GENCODE"), ("refseq", "RefSeq")):
            gg = g[g.anno == anno]; b, x = gg[bc].mean() / div, gg[xc].mean() / div
            nd = 4 if m == "Transcript" else 3
            r[f"{m} {lab} base"] = round(b, nd); r[f"{m} {lab} XGB"] = round(x, nd)
            r[f"{m} {lab} abs gain"] = round(x - b, nd); r[f"{m} {lab} rel gain (%)"] = round(100 * (x - b) / b, 1)
    rows.append(r)
order = {("PacBio", "StringTie"): 0, ("PacBio", "IsoQuant"): 1, ("ONT cDNA", "StringTie"): 2, ("ONT cDNA", "IsoQuant"): 3,
         ("ONT dRNA", "StringTie"): 4, ("ONT dRNA", "IsoQuant"): 5, ("Illumina", "StringTie"): 6, ("Illumina", "Scallop2"): 7}
t3 = pd.DataFrame(rows).sort_values(by=["Technology", "Assembler"], key=None)
t3 = t3.iloc[sorted(range(len(t3)), key=lambda i: order[(t3.iloc[i].Technology, t3.iloc[i].Assembler)])]
t3.to_csv(OUT / "table_S3.tsv", sep="\t", index=False)
md(t3, OUT / "table_S3.md",
   "**Table S3.** GENCODE- vs RefSeq-evaluated performance of GENCODE-trained Telos-XGB (mean over the test datasets of each "
   "technology). Site-level AuPR (TSS, TES) and transcript-level AuPR; abs gain = XGB - baseline; rel gain = abs / baseline.")
print(t3.to_string()); print(t2.head(3).to_string())
