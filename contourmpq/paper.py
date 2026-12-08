"""Regenerate the matched Polyp tables and PGFPlots figures."""

import csv
import math
from shutil import copyfile, which
import subprocess

from .protocol import ASSET_ROOT, COMPARATORS, DOMAINS, EFFECTS, LABELS, METRICS, PLOT_METRICS, SEEDS


TEMPLATES = ASSET_ROOT / "paper" / "figures"
FIGURES = ("paired_effects", "dataset_gains")
PLOT_FIELDS = ("dice", "bf1", "shd")
PLOT_EFFECTS = tuple(EFFECTS[index] for index in PLOT_METRICS)
METHOD_ORDER = tuple(LABELS)
DISTANCE_METRICS = ("surface_hd95", "assd")
DATASET_NAMES = ("Kvasir-SEG", "CVC-ColonDB", "CVC-ClinicDB")
METRIC_NAMES = ("Dice", "IoU", "BF1", "S-HD95", "ASSD", "NSD@3", "B-IoU@3")
DATASET_TABLE_METRICS = ("dice", "bf1_surface2", "surface_hd95")
ROW_END = r"\\"

ROLES = {
    "fp32": r"\scriptsize Full-precision reference",
    "uniform": r"\scriptsize Fixed-bit baseline",
    "global-mse": r"\scriptsize Full-grid control",
    "weighted-boundary": (
        r"\smash{\shortstack[r]{\scriptsize Theory-guided\\[-0.2ex]"
        r"\scriptsize boundary variants}\, $\left\{\vphantom{\begin{array}{c}"
        r"x\\x\\x\end{array}}\right.$}"
    ),
}


def read_rows(path, *keys):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in keys)
            if key in rows:
                raise ValueError(f"Duplicate paper statistic {key} in {path}")
            rows[key] = row
    return rows


def finite(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"Invalid paper statistic in {field}: {row[field]}")
    return value


def write_plot(output, prefix, groups, comparisons, draw_values):
    effects = ["row " + " ".join(
        f"{field} {field}_em {field}_ep" for field in PLOT_FIELDS
    )]
    for index, group in enumerate(groups):
        line = [str(index)]
        for effect in PLOT_EFFECTS:
            row = comparisons[(group, effect)]
            mean, low, high = (finite(row, field) for field in ("mean", "ci_low", "ci_high"))
            if low > high:
                raise ValueError(f"Invalid interval for {group}, {effect}")
            line.extend(f"{value:.10f}" for value in (mean, mean - low, high - mean))
        effects.append(" ".join(line))

    layout = read_rows(TEMPLATES / f"{prefix}_positions.csv", "row", "seed")
    draws = ["row seed dice bf1 shd dice_position bf1_position shd_position"]
    for index, group in enumerate(groups):
        for seed in SEEDS:
            positions = layout[(str(index), str(seed))]
            fields = [str(index), str(seed)]
            fields.extend(f"{value:.10f}" for value in draw_values[(group, seed)])
            fields.extend(positions[f"{metric}_position"] for metric in PLOT_FIELDS)
            draws.append(" ".join(fields))

    (output / f"{prefix}_effects.dat").write_text("\n".join(effects) + "\n", encoding="utf-8")
    (output / f"{prefix}_draws.dat").write_text("\n".join(draws) + "\n", encoding="utf-8")


def write_plot_data(stats_dir, output):
    matched = read_rows(stats_dir / "paired-holdout-effects.csv", "reference", "effect")
    comparators = [LABELS[method] for method in COMPARATORS]
    matched_draws = {
        (method, seed): [finite(matched[(method, effect)], f"seed_{seed}") for effect in PLOT_EFFECTS]
        for method in comparators
        for seed in SEEDS
    }
    write_plot(output, "paired_holdout", comparators, matched, matched_draws)

    by_dataset = read_rows(stats_dir / "dataset-holdout-effects.csv", "dataset", "effect")
    raw_draws = read_rows(stats_dir / "dataset-holdout-draws.csv", "dataset", "seed")
    dataset_draws = {
        (dataset, seed): [finite(raw_draws[(dataset, str(seed))], effect) for effect in PLOT_EFFECTS]
        for dataset in DOMAINS
        for seed in SEEDS
    }
    write_plot(output, "dataset_holdout", DOMAINS, by_dataset, dataset_draws)


def ranked_columns(rows, metrics):
    columns = []
    for metric in metrics:
        values = {method: finite(rows[method], metric) for method in METHOD_ORDER}
        ranked = sorted(
            METHOD_ORDER[1:], key=values.__getitem__, reverse=metric not in DISTANCE_METRICS
        )
        digits = 2 if metric in DISTANCE_METRICS else 4
        column = {method: f"{value:.{digits}f}" for method, value in values.items()}
        best, second = ranked[:2]
        column[best] = rf"\textbf{{{column[best]}}}"
        column[second] = rf"\underline{{{column[second]}}}"
        columns.append(column)
    return columns


def table_rows(columns, method_names):
    rows = []
    for method, name in zip(METHOD_ORDER, method_names):
        if method in ("uniform", "inverse-slope"):
            rows.append(r"\midrule")
        cells = [ROLES.get(method, ""), name, *(column[method] for column in columns)]
        rows.append(" & ".join(cells) + ROW_END)
    return rows


def write_tables(stats_dir, output):
    macro = read_rows(stats_dir / "table-2-polyp-holdout1249.csv", "method")
    columns = ranked_columns({method: macro[(label,)] for method, label in LABELS.items()}, METRICS)
    names = [*list(LABELS.values())[:-1], r"\textbf{ContourMPQ (ours)}"]
    headings = [
        name + (r"$\downarrow$" if key in DISTANCE_METRICS else r"$\uparrow$")
        for name, key in zip(METRIC_NAMES, METRICS)
    ]
    lines = [
        r"\begin{tabular}{@{}l@{\hspace{3pt}}lrrrrrrr@{}}",
        r"\toprule",
        " & ".join(("Evidence role", "Method", *headings)) + ROW_END,
        r"\midrule",
        *table_rows(columns, names),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (output / "table_2_polyp.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    dataset = read_rows(stats_dir / "table-3-polyp-holdout1249.csv", "method", "dataset")
    columns, headings = [], []
    for domain, name in zip(DOMAINS, DATASET_NAMES):
        rows = {method: dataset[(label, domain)] for method, label in LABELS.items()}
        columns.extend(ranked_columns(rows, DATASET_TABLE_METRICS))
        headings.append(rf"\multicolumn{{3}}{{c}}{{{name} ({rows['fp32']['cases']})}}")
    names = (
        "FP32", "Uniform W3", "Global MSE", "Inverse slope",
        "Weighted boundary", r"\textbf{ContourMPQ (ours)}",
    )
    lines = [
        r"\begin{tabular}{@{}l@{\hspace{3pt}}l rrr@{\hspace{5pt}}rrr@{\hspace{5pt}}rrr@{}}",
        r"\toprule",
        " & ".join(("", "", *headings)) + ROW_END,
        r"\cmidrule(lr){3-5}",
        r"\cmidrule(lr){6-8}",
        r"\cmidrule(l){9-11}",
        " & ".join(("Evidence role", "Method", *(("Dice", "BF1", "S-HD95") * len(DOMAINS)))) + ROW_END,
    ]
    lines.extend((r"\midrule", *table_rows(columns, names), r"\bottomrule", r"\end{tabular}"))
    (output / "table_3_polyp.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    appendix = read_rows(stats_dir / "appendix-holdout-intervals.csv", "comparator", "effect")
    appendix_names = ("Dice (pp)", "IoU", "Surface BF1", "S-HD95 (px)", "ASSD (px)", "NSD@3", "B-IoU@3")
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule"]
    for first, second in (COMPARATORS[:2], COMPARATORS[2:]):
        lines.extend([f"Metric & {LABELS[first]} & {LABELS[second]}" + ROW_END, r"\midrule"])
        for effect, name, digits in zip(EFFECTS, appendix_names, (2, 4, 4, 2, 2, 4, 4)):
            cells = [name]
            for method in (first, second):
                row = appendix[(LABELS[method], effect)]
                mean, low, high = (f"{finite(row, field):.{digits}f}" for field in ("mean", "ci_low", "ci_high"))
                cells.append(rf"\shortstack{{${mean}${ROW_END}[-0.25ex]$[{low},{high}]$}}")
            lines.append(" & ".join(cells) + ROW_END)
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (output / "appendix_holdout_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_paper(stats_dir, output, tex_only=False):
    if output.exists():
        raise ValueError(f"Choose a new output directory. Already exists: {output}")
    if not tex_only and which("pdflatex") is None:
        raise ValueError("Install pdfLaTeX to render the figures, or use --tex-only.")
    (output / "figure_data").mkdir(parents=True)
    (output / "tables").mkdir()

    write_plot_data(stats_dir, output / "figure_data")
    write_tables(stats_dir, output / "tables")
    for name in (*FIGURES, "effect_plot_style"):
        copyfile(TEMPLATES / f"{name}.tex", output / f"{name}.tex")
    if not tex_only:
        (output / "figures").mkdir()
        for name in FIGURES:
            result = subprocess.run(
                [
                    "pdflatex", "-halt-on-error", "-file-line-error", "-interaction=nonstopmode",
                    "-no-shell-escape", "-output-directory=figures", f"{name}.tex",
                ],
                cwd=output,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise ValueError(f"Could not render {name}. See {output / 'figures' / (name + '.log')}.")
    print(f"Wrote the matched Polyp paper artifacts to {output}")
