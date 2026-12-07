# Reference results

These aggregate CSVs accompany the matched Polyp results in the ContourMPQ preprint. They use the same 1,249-case holdout and Cal32 seeds 43–54. Uniform W3/A3 and FP32 MedSAM are fixed references.

| Paper location | CSV |
| --- | --- |
| Table 2 | [Matched comparison](table-2-polyp-holdout1249.csv) |
| Table 3 (Polyp) | [Scores by dataset](table-3-polyp-holdout1249.csv) |
| Figure 4 | [Paired effects against the four quantized comparators](paired-holdout-effects.csv) |
| Figure 5 | [Paired effects against Global-MSE by dataset](dataset-holdout-effects.csv) · [Individual draw effects](dataset-holdout-draws.csv) |
| Appendix | [Paired intervals for all seven metrics](appendix-holdout-intervals.csv) |

Mean gains and intervals in these files are expressed in the associated metric units. Dice gain is in percentage points. Surface HD95 and ASSD changes are oriented as reductions. [Render the paper artifacts](../paper/README.md) · [Recompute the summary from scored masks](../docs/reproduction.md#rebuild-the-holdout-tables-and-intervals)
