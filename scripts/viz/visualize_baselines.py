"""Visualization script for classical baseline model metrics on NIfTI data.

This script reads the per-configuration evaluation results written by
`scripts/metrics/evaluate_baseline.py` and, for every baseline configuration,
draws metric boxplots and comparative ROC curves
over all seeds, and the isolated ROC curve and confusion matrix of the run
selected on the validation cohort (never on test). `--svg` and `--pdf` also write
each figure in that vector format next to the PNG. `--study` and
`--where field=value[,value...]` plot only the selected configurations.
"""

import argparse
import sys

from dementia_boost.core.identity import Paradigm
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.catalog import add_selection_arguments, build_filter
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.viz.run_plots import plot_paradigm
from dementia_boost.viz.vector_options import add_vector_arguments, vector_formats


def main() -> None:
    """Generates all visualization artifacts for classical NIfTI baseline models."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_selection_arguments(parser)
    add_vector_arguments(parser)
    arguments = parser.parse_args()
    logger = setup_logger("visualize_baseline_nifti")
    layout = ResultsLayout()

    try:
        plotted = plot_paradigm(
            layout,
            Paradigm.BASELINE,
            logger,
            vector_formats=vector_formats(arguments),
            selection=build_filter(
                layout, study=arguments.study, where=arguments.where
            ),
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(f"Failed to generate plots: {error}")
        sys.exit(1)

    if not plotted:
        logger.error("No baseline results found. Run evaluate_baseline.py first.")
        sys.exit(1)
    logger.info(
        f"Success! Baseline plots generated for {len(plotted)} configuration(s)."
    )


if __name__ == "__main__":
    main()
