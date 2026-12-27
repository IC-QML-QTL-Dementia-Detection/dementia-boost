"""Figures of a parameter study, or of a batch comparison against a reference.

From the results of the selected configurations (`--study`, `--where`,
`--paradigm`, `--exclude`), this script draws every figure that applies
(`dementia_boost.viz.study_plots`):

- for every configuration, of any paradigm, the metric by seed and fold, with
  the seed and fold means, on one colour scale for the selection, and each
  fold's selected backbone outlined for a baseline;
- for the quantum configurations, the metric over qubits and layers, one
  heatmap per combination of the other varying fields;
- the metric against the circuit learning rate and against the circuit weight
  count, one line per combination of the other varying fields;
- each Ansatz with and without re-uploading, per embedding, with the seed
  values, the 95% seed interval, and the fold spread.

Validation is drawn; `--test` also draws the test figures (`*_test.png`), for
the configurations a study has confirmed. The figures go to
`plots/studies/<study>/` under the results root (`plots/studies/selection/`
without a study), or to `--output-dir`.

`--comparison FILE` draws instead a batch comparison written by
`compare_configurations.py --reference`: every candidate's paired differences
against the reference and, if it was run with `--patients`, the bootstrap
distribution of each candidate's patient-level difference. These go to
`plots/comparisons/<file name>/`.

    uv run scripts/viz/visualize_study.py --study lr_search
    uv run scripts/viz/visualize_study.py --study confirmation --test --pdf
    uv run scripts/viz/visualize_study.py --paradigm baseline
    uv run scripts/viz/visualize_study.py \\
        --comparison data/results/metrics/comparisons/317a01b743fb_reference.json
"""

import argparse
import json
import os
import sys

import matplotlib

from dementia_boost.core.layout import ResultsLayout
from dementia_boost.models.weight_counts import weight_counts
from dementia_boost.telemetry.catalog import (
    add_selection_arguments,
    build_filter,
    load_results,
)
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.telemetry.report import REPORT_METRICS
from dementia_boost.viz.study_plots import plot_comparison, plot_study
from dementia_boost.viz.study_visualizer import StudyVisualizer
from dementia_boost.viz.vector_options import add_vector_arguments, vector_formats


def main() -> None:
    """Draws the study figures or the batch comparison figures."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_selection_arguments(parser, paradigms=True)
    parser.add_argument(
        "--exclude", nargs="+", default=[], metavar="CONFIG_ID", help="leave out"
    )
    parser.add_argument(
        "--metric", default="auc", choices=REPORT_METRICS, help="metric to draw"
    )
    parser.add_argument(
        "--test", action="store_true", help="also draw the test figures"
    )
    parser.add_argument(
        "--comparison",
        metavar="FILE",
        help="draw this batch comparison instead of the study figures",
    )
    parser.add_argument("--output-dir", default=None, help="where to write")
    parser.add_argument("--root", default=None, help="results root to read from")
    add_vector_arguments(parser)
    arguments = parser.parse_args()
    matplotlib.use("Agg")
    logger = setup_logger("visualize_study")
    layout = ResultsLayout(arguments.root) if arguments.root else ResultsLayout()

    try:
        if arguments.comparison:
            stem = os.path.splitext(os.path.basename(arguments.comparison))[0]
            output_dir = arguments.output_dir or os.path.join(
                layout.root, "plots", "comparisons", stem
            )
            with open(arguments.comparison) as handle:
                comparison = json.load(handle)
            drawn = plot_comparison(
                comparison,
                StudyVisualizer(output_dir, vector_formats(arguments)),
                arguments.metric,
            )
        else:
            selection = build_filter(
                layout,
                paradigms=arguments.paradigm,
                study=arguments.study,
                where=arguments.where,
                exclude=arguments.exclude,
            )
            output_dir = arguments.output_dir or os.path.join(
                layout.root, "plots", "studies", arguments.study or "selection"
            )
            drawn = plot_study(
                load_results(layout, selection, "val"),
                StudyVisualizer(output_dir, vector_formats(arguments)),
                arguments.metric,
                load_results(layout, selection, "test") if arguments.test else None,
                weight_counts,
            )
    except (FileNotFoundError, KeyError, ValueError) as error:
        logger.error(f"Failed to draw the figures: {error}")
        sys.exit(1)

    if not drawn:
        logger.error("Nothing to draw: no configuration of the selection has results.")
        sys.exit(1)
    logger.info(f"Drew {drawn} in {output_dir}")


if __name__ == "__main__":
    main()
