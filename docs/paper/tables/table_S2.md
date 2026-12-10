**Table S2.** Transcript-level sensitivity and precision of the input assemblies (GENCODE-trained models). Sensitivity = reference multi-exon transcripts matched exactly (gffcompare '=') / all multi-exon reference transcripts on the evaluation sequences (everything except chr1-10): GENCODE v49 basic n = 116,404; RefSeq RS_2025_08 n = 96,282. It equals the maximum recall of the transcript PR curve. Precision = matched / assembled transcripts on the evaluation sequences (unthresholded). Candidate-level AuPR = Stage II average precision with the assembled candidates as the recall denominator. RefSeq columns use the RefSeq-genome alignments/assemblies, so assembly sizes differ slightly.

| Technology | Dataset | Assembler | Read depth (M) | Assembled tx (eval. seqs) | Matched (=) GENCODE | Sensitivity GENCODE (%) | Precision GENCODE (%) | Sensitivity RefSeq (%) | Precision RefSeq (%) | Sensitivity GENCODE -R (%) | Transcript AuPR baseline | Transcript AuPR Telos-XGB | Candidate-level AuPR baseline | Candidate-level AuPR Telos-XGB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PacBio | ENCFF694DIE | StringTie | [FILL] | 12184 | 5456 | 4.7 | 44.8 | 7.0 | 49.6 | [FILL] | 0.0355 | 0.0384 | 0.71 | 0.82 |
| PacBio | ENCFF694DIE | IsoQuant | [FILL] | 8355 | 4454 | 3.8 | 53.3 | 5.1 | 57.2 | [FILL] | 0.0306 | 0.0323 | 0.79 | 0.85 |
| PacBio | ENCFF563QZR | StringTie | [FILL] | 24832 | 10744 | 9.2 | 43.3 | 13.6 | 48.0 | [FILL] | 0.0713 | 0.073 | 0.77 | 0.79 |
| PacBio | ENCFF563QZR | IsoQuant | [FILL] | 16822 | 8848 | 7.6 | 52.6 | 10.0 | 56.4 | [FILL] | 0.0589 | 0.0624 | 0.76 | 0.82 |
| PacBio | ENCFF370NFS | StringTie | [FILL] | 18379 | 8973 | 7.7 | 48.8 | 11.3 | 54.2 | [FILL] | 0.0624 | 0.0637 | 0.81 | 0.83 |
| PacBio | ENCFF370NFS | IsoQuant | [FILL] | 14207 | 7786 | 6.7 | 54.8 | 8.8 | 59.3 | [FILL] | 0.0531 | 0.0565 | 0.78 | 0.85 |
| ONT cDNA | ERR6053079 | StringTie | [FILL] | 9014 | 4292 | 3.7 | 47.6 | 5.3 | 50.9 | [FILL] | 0.0278 | 0.0295 | 0.74 | 0.8 |
| ONT cDNA | ERR6053079 | IsoQuant | [FILL] | 4232 | 2872 | 2.5 | 67.9 | 3.1 | 70.1 | [FILL] | 0.0207 | 0.0217 | 0.83 | 0.88 |
| ONT cDNA | ENCFF263YFG | StringTie | [FILL] | 18522 | 6650 | 5.7 | 35.9 | 8.4 | 39.3 | [FILL] | 0.0371 | 0.0421 | 0.65 | 0.74 |
| ONT cDNA | ENCFF263YFG | IsoQuant | [FILL] | 7851 | 4124 | 3.5 | 52.5 | 4.6 | 54.7 | [FILL] | 0.0256 | 0.0288 | 0.73 | 0.83 |
| ONT cDNA | cDNA NA12878 | StringTie | [FILL] | 27228 | 7640 | 6.6 | 28.1 | 10.0 | 31.0 | [FILL] | 0.0358 | 0.0444 | 0.54 | 0.68 |
| ONT cDNA | cDNA NA12878 | IsoQuant | [FILL] | 11295 | 4562 | 3.9 | 40.4 | 5.2 | 43.7 | [FILL] | 0.0238 | 0.0305 | 0.6 | 0.78 |
| ONT dRNA | ERR6053059 | StringTie | [FILL] | 4810 | 2997 | 2.6 | 62.3 | 3.5 | 63.1 | [FILL] | 0.0214 | 0.0226 | 0.83 | 0.88 |
| ONT dRNA | ERR6053059 | IsoQuant | [FILL] | 2280 | 1928 | 1.7 | 84.6 | 2.1 | 86.3 | [FILL] | 0.0153 | 0.0155 | 0.92 | 0.94 |
| ONT dRNA | ENCFF771DIX | StringTie | [FILL] | 13189 | 6917 | 5.9 | 52.4 | 8.5 | 56.0 | [FILL] | 0.0467 | 0.0492 | 0.78 | 0.83 |
| ONT dRNA | ENCFF771DIX | IsoQuant | [FILL] | 6010 | 4585 | 3.9 | 76.3 | 5.0 | 79.4 | [FILL] | 0.035 | 0.0357 | 0.88 | 0.9 |
| ONT dRNA | ENCFF155CFF | StringTie | [FILL] | 7862 | 4358 | 3.7 | 55.4 | 5.2 | 57.4 | [FILL] | 0.0299 | 0.032 | 0.8 | 0.85 |
| ONT dRNA | ENCFF155CFF | IsoQuant | [FILL] | 3331 | 2763 | 2.4 | 82.9 | 3.0 | 84.4 | [FILL] | 0.0216 | 0.0218 | 0.9 | 0.92 |
| Illumina | SRR307911 | StringTie | [FILL] | 20791 | 7861 | 6.8 | 37.8 | 9.7 | 39.1 | [FILL] | 0.0452 | 0.053 | 0.67 | 0.78 |
| Illumina | SRR307911 | Scallop2 | [FILL] | 28592 | 10121 | 8.7 | 35.4 | 11.4 | 34.6 | [FILL] | 0.0593 | 0.0667 | 0.69 | 0.77 |
| Illumina | SRR545695 | StringTie | [FILL] | 17317 | 5774 | 5.0 | 33.3 | 7.3 | 34.4 | [FILL] | 0.0291 | 0.0355 | 0.59 | 0.72 |
| Illumina | SRR545695 | Scallop2 | [FILL] | 27504 | 7421 | 6.4 | 27.0 | 8.9 | 26.7 | [FILL] | 0.0348 | 0.0416 | 0.56 | 0.67 |
| Illumina | SRR315334 | StringTie | [FILL] | 16947 | 7589 | 6.5 | 44.8 | 9.3 | 46.2 | [FILL] | 0.0476 | 0.0528 | 0.74 | 0.82 |
| Illumina | SRR315334 | Scallop2 | [FILL] | 20431 | 9811 | 8.4 | 48.0 | 11.0 | 47.2 | [FILL] | 0.0637 | 0.0678 | 0.77 | 0.82 |
| Illumina | SRR534307 | StringTie | [FILL] | 31176 | 10588 | 9.1 | 34.0 | 13.9 | 37.2 | [FILL] | 0.0628 | 0.068 | 0.69 | 0.75 |
| Illumina | SRR534307 | Scallop2 | [FILL] | 37862 | 12419 | 10.7 | 32.8 | 14.8 | 33.3 | [FILL] | 0.0699 | 0.0754 | 0.67 | 0.72 |
| Illumina | SRR545723 | StringTie | [FILL] | 29611 | 8334 | 7.2 | 28.1 | 10.7 | 31.2 | [FILL] | 0.049 | 0.0579 | 0.7 | 0.81 |
| Illumina | SRR545723 | Scallop2 | [FILL] | 35963 | 9360 | 8.0 | 26.0 | 11.4 | 26.7 | [FILL] | 0.0535 | 0.0623 | 0.68 | 0.78 |
| Illumina | SRR315323 | StringTie | [FILL] | 16730 | 6112 | 5.3 | 36.5 | 7.3 | 36.7 | [FILL] | 0.0327 | 0.0403 | 0.64 | 0.78 |
| Illumina | SRR315323 | Scallop2 | [FILL] | 23446 | 7242 | 6.2 | 30.9 | 8.3 | 30.0 | [FILL] | 0.0372 | 0.0455 | 0.62 | 0.75 |
| Illumina | SRR534319 | StringTie | [FILL] | 17669 | 4945 | 4.2 | 28.0 | 6.2 | 28.8 | [FILL] | 0.0202 | 0.026 | 0.48 | 0.62 |
| Illumina | SRR534319 | Scallop2 | [FILL] | 25753 | 6489 | 5.6 | 25.2 | 7.6 | 24.4 | [FILL] | 0.0265 | 0.0325 | 0.48 | 0.6 |
| Illumina | SRR534291 | StringTie | [FILL] | 21726 | 7086 | 6.1 | 32.6 | 9.0 | 34.0 | [FILL] | 0.0392 | 0.044 | 0.63 | 0.71 |
| Illumina | SRR534291 | Scallop2 | [FILL] | 22459 | 9804 | 8.4 | 43.7 | 11.3 | 43.0 | [FILL] | 0.0613 | 0.0632 | 0.74 | 0.77 |
| Illumina | SRR387661 | StringTie | [FILL] | 24107 | 7652 | 6.6 | 31.7 | 9.7 | 33.2 | [FILL] | 0.0407 | 0.0476 | 0.63 | 0.73 |
| Illumina | SRR387661 | Scallop2 | [FILL] | 32389 | 10000 | 8.6 | 30.9 | 11.4 | 29.8 | [FILL] | 0.0536 | 0.0606 | 0.63 | 0.71 |
