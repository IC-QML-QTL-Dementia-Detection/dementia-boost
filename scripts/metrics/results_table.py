"""Results of many configurations side by side, ranked on validation.

One row per configuration: its varying fields as a label, its runs, seeds, and
folds, its circuit and trainable weight counts, and per metric the validation
mean with a 95% seed interval (each seed averaged over its folds first, then a
t interval over the seeds), the spread across seeds and across folds, and the
runs that predict a single class. Rows are sorted on a validation metric. Test
columns, with the per-seed fold ensemble, are added only with `--test`, for the
configurations a study has confirmed; they never order the table.

The Markdown table is printed; `--csv` writes every column (all statistics and
the configuration fields), `--markdown` the printed table.

    uv run scripts/metrics/results_table.py --study lr_search
    uv run scripts/metrics/results_table.py --paradigm qiskit_qtl \\
        --where ansatz=paper --where n_qubits=6 --sort f1_score
    uv run scripts/metrics/results_table.py --study confirmation --test \\
        --csv confirmation.csv

`--where field=value[,value...]` keeps the configurations whose field has one
of the values (`none` for an unset field); a condition on a field a paradigm
cannot set leaves that paradigm in the table. The configurations of a study
that have no results yet are listed under the table.
"""

import argparse
import os
import sys

from dementia_boost.core.identity import Paradigm
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.models.weight_counts import weight_counts
from dementia_boost.telemetry.catalog import (
    build_filter,
    load_results,
    study_configurations,
)
from dementia_boost.telemetry.report import REPORT_METRICS
from dementia_boost.telemetry.results_table import (
    format_markdown,
    rank_rows,
    results_rows,
    table_columns,
)
from dementia_boost.telemetry.run_table import write_csv


def main() -> None:
    """Prints the results table and writes it to the requested files."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--paradigm",
        action="append",
        choices=[paradigm.value for paradigm in Paradigm],
        help="only this paradigm (repeatable)",
    )
    parser.add_argument("--study", metavar="NAME", help="only this study's cells")
    parser.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="FIELD=VALUE[,VALUE...]",
        help="only configurations whose field has one of the values (repeatable)",
    )
    parser.add_argument(
        "--exclude", nargs="+", default=[], metavar="CONFIG_ID", help="leave out"
    )
    parser.add_argument(
        "--sort",
        default="auc",
        choices=REPORT_METRICS,
        help="validation metric to rank on (default: auc)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(REPORT_METRICS),
        choices=REPORT_METRICS,
        help="metrics in the printed table (the CSV has all)",
    )
    parser.add_argument(
        "--test", action="store_true", help="add the test columns (never sorted on)"
    )
    parser.add_argument("--csv", metavar="PATH", help="write every column to CSV")
    parser.add_argument("--markdown", metavar="PATH", help="write the printed table")
    parser.add_argument("--root", default=None, help="results root to read from")
    arguments = parser.parse_args()
    layout = ResultsLayout(arguments.root) if arguments.root else ResultsLayout()

    try:
        selection = build_filter(
            layout,
            paradigms=arguments.paradigm,
            study=arguments.study,
            where=arguments.where,
            exclude=arguments.exclude,
        )
        val_results = load_results(layout, selection, "val")
        test_results = (
            load_results(layout, selection, "test") if arguments.test else None
        )
        rows = rank_rows(
            results_rows(val_results, test_results, weight_counts), arguments.sort
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"Cannot build the table: {error}", file=sys.stderr)
        sys.exit(1)

    table = format_markdown(rows, arguments.metrics, arguments.sort, arguments.test)
    print(table)
    if arguments.study:
        missing = [
            configuration
            for configuration in study_configurations(arguments.study, layout)
            if configuration not in val_results
            and configuration not in arguments.exclude
        ]
        if missing:
            print(f"\nCells of {arguments.study} without results: {missing}")
    if arguments.csv:
        write_csv(rows, table_columns(arguments.test), arguments.csv)
        print(f"\nWritten to {arguments.csv}")
    if arguments.markdown:
        os.makedirs(os.path.dirname(os.path.abspath(arguments.markdown)), exist_ok=True)
        with open(arguments.markdown, "w") as handle:
            handle.write(table + "\n")
        print(f"Written to {arguments.markdown}")


if __name__ == "__main__":
    main()
