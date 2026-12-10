"""Visualization script comparing the metric distributions of all configurations.

This script reads the evaluation results of every configuration of every
paradigm (written by the `evaluate_*` scripts) and draws, for the test cohort and
for the validation cohort, one figure with a box per configuration and metric to
`data/results/plots/metric_comparison_<cohort>.png`. Use it to compare, for
example, the embeddings of the Qiskit quantum head against the baseline and CTL
references. Configurations without results simply do not appear.

By default the legend names each configuration by the fields that vary among
the drawn ones (`ctl`, `qiskit_qtl | ansatz trainable_zz`). `--production`
writes a second set of figures, with short presentation names, for posters and
papers; it does not overwrite the default figures. `--svg` and `--pdf` also
write each figure in that vector format next to the PNG. `--paradigm`,
`--study`, and `--where field=value[,value...]` draw only the selected
configurations, and `--exclude` leaves the given ones out (look the IDs up with
`list_runs.py`); the figures keep their names, so they replace the full ones.
"""

import argparse
import sys

import matplotlib

from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.catalog import add_selection_arguments, build_filter
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.viz.run_plots import plot_metric_comparisons
from dementia_boost.viz.vector_options import add_vector_arguments, vector_formats


def main() -> None:
    """Generates the cross-configuration metric comparison figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--production",
        action="store_true",
        help="Use the short presentation names (for example 'QTL (Qiskit), "
        "ZZ-Feature Map') and write metric_comparison_<cohort>_production.png.",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        metavar="CONFIG_ID",
        help="Leave these configurations out of the figures.",
    )
    add_selection_arguments(parser, paradigms=True)
    add_vector_arguments(parser)
    arguments = parser.parse_args()
    matplotlib.use("Agg")
    logger = setup_logger("visualize_comparison_nifti")
    layout = ResultsLayout()

    try:
        drawn = plot_metric_comparisons(
            layout,
            logger,
            production=arguments.production,
            vector_formats=vector_formats(arguments),
            exclude=arguments.exclude,
            selection=build_filter(
                layout, arguments.paradigm, arguments.study, arguments.where
            ),
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(f"Failed to generate plots: {error}")
        sys.exit(1)

    if not drawn:
        logger.error("No evaluation results found. Run the evaluate_* scripts first.")
        sys.exit(1)
    logger.info(f"Success! Comparison figures generated for cohorts {list(drawn)}.")


if __name__ == "__main__":
    main()
