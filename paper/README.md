# Paper artifact replay

From the repository root, regenerate the matched Polyp artifacts with Python 3.12 and pdfLaTeX. Install the TeX Live packages for standalone, newtx, PGF/TikZ, and PGFPlots.

~~~bash
bash scripts/reproduce/paper.sh --output runs/paper
~~~

The command reads the released aggregate CSVs in `reference/`, writes the PGFPlots inputs, and compiles the original plot templates. Each gray dot represents one of calibration seeds 43–54. The stored vertical positions preserve the paper's strip layout. Pass `--tex-only` to prepare the LaTeX and plot data with Python alone.

| Paper artifact | Generated file under `runs/paper/` |
| --- | --- |
| Figure 4 | `figures/paired_effects.pdf` |
| Figure 5 | `figures/dataset_gains.pdf` |
| Table 2 | `tables/table_2_polyp.tex` |
| Table 3 (Polyp block) | `tables/table_3_polyp.tex` |
| Appendix matched paired intervals | `tables/appendix_holdout_table.tex` |

To render artifacts from a rerun, point the same command to the directory produced by `contourmpq summarize`. The scalar metrics and each draw's plotted values then come from the rerun's case-score CSVs. The matched evaluation begins with the three Polyp datasets, the official MedSAM ViT-B weights, and CUDA. [Evaluation and scoring](../docs/reproduction.md)

The method schematic in Figure 1 accompanies the manuscript. Figure 2 draws on a selected probe trace, and Figure 3 draws on saved case masks and the adapted baselines. Table 1, the ISIC block of Table 3, the appendix full-pool comparisons, and the radius sensitivity study come from separate experiment records.
