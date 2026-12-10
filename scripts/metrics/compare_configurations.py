"""Compares two configurations seed by seed on the test and validation cohorts.

Each seed's metric is first averaged over its folds (seeds that did not run
every fold are left out); for every seed both configurations ran, the
difference `first - second` of each fold-averaged metric is taken, and the
script reports wins and losses, the median difference, the Hodges-Lehmann
estimate with a 95% interval, and the Wilcoxon signed-rank p-value, raw and
Holm-adjusted over the metrics (see `dementia_boost.telemetry.statistics`).
Test comes first; validation is the development cohort. Both configurations
are scored on the same patients, so this measures the noise of the seed, not
of the patients.

`--patients` adds the patient-level view: each seed's slice probabilities are
averaged per patient (on test over the seed's fold models, on validation each
patient from the fold that validated it), the seed-mean metric is computed over
the patients, and a class-stratified bootstrap over the patients gives a 95%
interval for each configuration and for their difference. It needs results
files evaluated with subject IDs.

    uv run scripts/metrics/compare_configurations.py FIRST_CONFIG SECOND_CONFIG
    uv run scripts/metrics/compare_configurations.py ed2f03b85c3f 62d37719d958 \\
        --root data/server --patients

Batch mode compares many candidates with one reference: `--reference REF`
with the candidates named, or selected with `--study`, `--where`, or
`--paradigm` (the reference itself is left out). Each candidate is compared as
`candidate - reference`, and the p-values are Holm-adjusted over every
(candidate, metric) test of the cohort. It runs on validation only unless
`--test` is given. One table per cohort and printed metric (`--metrics`,
default AUC-ROC), rows ordered by the validation Hodges-Lehmann estimate of the
first; every metric is in the JSON file. `--patients` adds each candidate's
patient-level difference with its bootstrap interval, and keeps the resampled
differences in the JSON file for `visualize_study.py --comparison`.

    uv run scripts/metrics/compare_configurations.py --reference 317a01b743fb \\
        --study lr_search
    uv run scripts/metrics/compare_configurations.py --reference 317a01b743fb \\
        --study confirmation --test --patients --metrics auc recall f1_score
"""

import argparse
import json
import os
import sys
from typing import Any

from dementia_boost.core.identity import Paradigm
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.catalog import (
    add_selection_arguments,
    build_filter,
    compact_labels,
)
from dementia_boost.telemetry.catalog import load_results as load_selected
from dementia_boost.telemetry.report import REPORT_METRICS
from dementia_boost.telemetry.statistics import (
    DEFAULT_RESAMPLES,
    bootstrap_patients,
    compare_paired,
    compare_with_reference,
)

COHORTS: tuple[str, ...] = ("test", "val")


def load_results(layout: ResultsLayout, config: str, cohort: str) -> dict[str, Any]:
    """Loads a configuration's results on one cohort, whatever its paradigm.

    Args:
        layout: The results layout to read from.
        config: The configuration ID.
        cohort: `test` or `val`.

    Returns:
        The results payload.

    Raises:
        FileNotFoundError: If no paradigm has results for the configuration.
    """
    for paradigm in Paradigm:
        if config in layout.configs_with_metrics(paradigm, cohort):
            with open(layout.metrics_path(paradigm, config, cohort)) as file:
                return json.load(file)
    raise FileNotFoundError(
        f"No {cohort} results for configuration {config!r} under {layout.root}."
    )


def format_comparison(result: dict[str, Any]) -> str:
    """Renders one cohort's comparison as a Markdown table.

    Args:
        result: Output of `compare_paired`.

    Returns:
        A heading line and one table row per metric.
    """
    lines = [
        f"{result['cohort']}: {result['pairs']} paired seeds, each averaged over "
        f"{result['folds']} folds (same initial weights: "
        f"{result['same_initial_weights']})",
        "| Metric | Wins | Losses | Ties | Median diff | Hodges-Lehmann (95% CI) "
        "| p | p (Holm) |",
        "|" + " :-- |" * 8,
    ]
    for metric, row in result["metrics"].items():
        low, high = row["interval"]
        lines.append(
            f"| {metric} | {row['wins']} | {row['losses']} | {row['ties']} "
            f"| {row['median_difference']:+.4f} "
            f"| {row['hodges_lehmann']:+.4f} ({low:+.4f}, {high:+.4f}) "
            f"| {row['p_value']:.3g} | {row['p_value_holm']:.3g} |"
        )
    return "\n".join(lines)


def format_patients(cohort: str, result: dict[str, Any]) -> str:
    """Renders one cohort's patient-level comparison as a Markdown table.

    Args:
        cohort: The cohort name.
        result: Output of `bootstrap_patients` with a second configuration.

    Returns:
        A heading line and one table row per metric.
    """

    def cell(entry: dict[str, Any]) -> str:
        """Formats a value with its interval."""
        low, high = entry["interval"]
        return f"{entry['value']:.3f} ({low:.3f}, {high:.3f})"

    lines = [
        f"{cohort}, per patient: {result['patients']} patients, "
        f"{result['resamples']} resamples (95% intervals)",
        "| Metric | First | Second | Difference |",
        "|" + " :-- |" * 4,
    ]
    for metric in result["first"]:
        lines.append(
            f"| {metric} | {cell(result['first'][metric])} "
            f"| {cell(result['second'][metric])} "
            f"| {cell(result['difference'][metric])} |"
        )
    return "\n".join(lines)


def format_batch(
    result: dict[str, Any],
    labels: dict[str, str],
    metric: str,
    order: list[str],
) -> str:
    """Renders one cohort and metric of a batch comparison as a Markdown table.

    Args:
        result: Output of `compare_with_reference`, with `patients` (per
            candidate, `bootstrap_patients` against the reference) if the
            patient view was asked for.
        labels: Mapping of `config_id` to its label.
        metric: The metric to show.
        order: The candidates, in display order.

    Returns:
        A heading line and one table row per candidate.
    """
    patients = result.get("patients")
    lines = [
        f"{result['cohort']}, {metric}: candidate - reference "
        f"({labels[result['reference']]}, {result['reference']}); Holm over "
        f"{result['family']} tests",
        "| Candidate | Label | Pairs | Wins | Losses | Hodges-Lehmann (95% CI) "
        "| p | p (Holm) |" + (" Per patient (95% CI) |" if patients else ""),
        "|" + " :-- |" * (9 if patients else 8),
    ]
    for configuration in order:
        compared = result["candidates"][configuration]
        row = compared["metrics"][metric]
        low, high = row["interval"]
        line = (
            f"| {configuration} | {labels[configuration]} | {compared['pairs']} "
            f"| {row['wins']} | {row['losses']} "
            f"| {row['hodges_lehmann']:+.4f} ({low:+.4f}, {high:+.4f}) "
            f"| {row['p_value']:.3g} | {row['p_value_holm']:.3g} |"
        )
        if patients:
            difference = patients[configuration]["difference"][metric]
            low, high = difference["interval"]
            line += f" {difference['value']:+.3f} ({low:+.3f}, {high:+.3f}) |"
        lines.append(line)
    return "\n".join(lines)


def compare_pair(arguments: argparse.Namespace, layout: ResultsLayout) -> None:
    """Compares two configurations on test and validation and reports it.

    Args:
        arguments: The parsed arguments, with two `configs`.
        layout: The results layout to read from and write to.
    """
    first_id, second_id = arguments.configs
    results: dict[str, Any] = {}
    for cohort in COHORTS:
        first = load_results(layout, first_id, cohort)
        second = load_results(layout, second_id, cohort)
        results[cohort] = compare_paired(first, second, REPORT_METRICS)
        if arguments.patients:
            results[cohort]["patients"] = bootstrap_patients(
                first,
                REPORT_METRICS,
                n_resamples=arguments.resamples,
                seed=arguments.bootstrap_seed,
                other=second,
            )

    output = arguments.output or os.path.join(
        layout.root, "metrics", "comparisons", f"{first_id}_vs_{second_id}.json"
    )
    _write(output, {"first": first_id, "second": second_id, **results})
    for cohort in COHORTS:
        print(format_comparison(results[cohort]), end="\n\n")
        if arguments.patients:
            print(format_patients(cohort, results[cohort]["patients"]), end="\n\n")
    print(f"Written to {output}")


def compare_batch(arguments: argparse.Namespace, layout: ResultsLayout) -> None:
    """Compares every candidate with the reference and reports it.

    Args:
        arguments: The parsed arguments, with `reference`, the explicit
            `configs`, and the selection.
        layout: The results layout to read from and write to.

    Raises:
        ValueError: If no candidate is named or selected.
    """
    selection = build_filter(
        layout, arguments.paradigm, arguments.study, arguments.where
    )
    if not (
        arguments.configs or arguments.paradigm or arguments.study or arguments.where
    ):
        raise ValueError(
            "Name the candidates, or select them with --study, --where, or --paradigm."
        )
    cohorts = COHORTS[::-1] if arguments.test else ("val",)
    results: dict[str, Any] = {}
    specs: dict[str, dict] = {}
    for cohort in cohorts:
        reference = load_results(layout, arguments.reference, cohort)
        candidates = {
            configuration: load_results(layout, configuration, cohort)
            for configuration in arguments.configs
        }
        if arguments.paradigm or arguments.study or arguments.where:
            candidates.update(load_selected(layout, selection, cohort))
        candidates.pop(arguments.reference, None)
        results[cohort] = compare_with_reference(reference, candidates, REPORT_METRICS)
        if arguments.patients:
            results[cohort]["patients"] = {
                configuration: bootstrap_patients(
                    payload,
                    REPORT_METRICS,
                    n_resamples=arguments.resamples,
                    seed=arguments.bootstrap_seed,
                    other=reference,
                    keep_resamples=True,
                )
                for configuration, payload in candidates.items()
            }
        specs |= {
            configuration: payload["configuration"]["spec"]
            for configuration, payload in [
                (arguments.reference, reference),
                *candidates.items(),
            ]
        }

    labels = compact_labels(specs)
    ranking = arguments.metrics[0]
    validation = results["val"]["candidates"]
    order = sorted(
        validation,
        key=lambda c: (-validation[c]["metrics"][ranking]["hodges_lehmann"], c),
    )
    output = arguments.output or os.path.join(
        layout.root,
        "metrics",
        "comparisons",
        f"{arguments.reference}_reference.json",
    )
    _write(output, {"reference": arguments.reference, "labels": labels, **results})
    for cohort in cohorts:
        for metric in arguments.metrics:
            print(format_batch(results[cohort], labels, metric, order), end="\n\n")
    print(f"Written to {output}")


def _write(path: str, payload: dict[str, Any]) -> None:
    """Writes a comparison as JSON, creating its directory.

    Args:
        path: Destination file.
        payload: The comparison.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as file:
        json.dump(payload, file, indent=2)


def main() -> None:
    """Compares two configurations, or many with a reference, and writes JSON."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "configs",
        nargs="*",
        metavar="CONFIG_ID",
        help="two configurations to compare, or candidates with --reference",
    )
    parser.add_argument(
        "--reference",
        metavar="CONFIG_ID",
        help="compare every candidate with this configuration (batch mode)",
    )
    add_selection_arguments(parser, paradigms=True)
    parser.add_argument(
        "--test",
        action="store_true",
        help="batch mode: also compare on test (validation only by default)",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["auc"],
        choices=REPORT_METRICS,
        help="batch mode: metrics to print, the first orders the rows "
        "(every metric is compared and written to the JSON file)",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Results root to read from (default: the project's results).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="JSON file to write (default: metrics/comparisons/ under the root).",
    )
    parser.add_argument(
        "--patients",
        action="store_true",
        help="Also compare per patient, with a bootstrap over the patients.",
    )
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    arguments = parser.parse_args()
    layout = ResultsLayout(arguments.root) if arguments.root else ResultsLayout()

    try:
        if arguments.reference is not None:
            compare_batch(arguments, layout)
        elif len(arguments.configs) == 2:
            compare_pair(arguments, layout)
        else:
            raise ValueError(
                "Give two configurations, or a --reference and the candidates."
            )
    except (FileNotFoundError, ValueError) as error:
        print(f"Cannot compare: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
