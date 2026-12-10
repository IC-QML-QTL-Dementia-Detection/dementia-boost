"""Comparative report across paradigms.

The report leads with the mean and standard deviation of every metric over the
runs of a paradigm's configuration (every fold and seed), measured on the test
cohort, with the spread across seeds and across folds next to them, the test
metrics of the run that was selected on validation, and the per-seed ensemble
of the fold models. The same statistics are also given for the validation
cohort, which is the development cohort: it selects each fold's backbone and
monitors training. No run is chosen on test metrics. For each cohort and fold
the report also gives the accuracy of always answering the majority class and,
per paradigm, how many runs predicted a single class, per fold and in total.
"""

from collections.abc import Mapping
from typing import Any

from dementia_boost.core.identity import Paradigm
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.catalog import (
    ConfigurationFilter,
    selected_configurations,
)
from dementia_boost.telemetry.selection import select_best_run
from dementia_boost.telemetry.statistics import (
    count_collapsed_runs,
    fold_ensemble,
    majority_class_accuracy,
    runs_by_fold,
    spread_by_seed_and_fold,
)

REPORT_METRICS = ("accuracy", "precision", "recall", "f1_score", "auc")
SELECTION_RULE = "validation AUC-ROC, then F1-score, then lowest log loss"
DELTA_PAIRS = (
    (Paradigm.CTL, Paradigm.BASELINE),
    (Paradigm.QISKIT_QTL, Paradigm.BASELINE),
    (Paradigm.QISKIT_QTL, Paradigm.CTL),
)


def calculate_percentage_delta(base: float, new: float) -> float:
    """Computes the relative percentage change between two scalar metrics.

    Args:
        base: Reference metric score.
        new: Compared metric score.

    Returns:
        The percentage change from base to new. Returns 0.0 if base is zero.
    """
    if base == 0.0:
        return 0.0
    return ((new - base) / base) * 100.0


def resolve_configuration(
    layout: ResultsLayout,
    paradigm: Paradigm | str,
    requested: str | None = None,
    selection: ConfigurationFilter | None = None,
) -> str | None:
    """Chooses the configuration a paradigm contributes to a report.

    Only configurations evaluated on both validation and test, and kept by the
    selection, can be reported.

    Args:
        layout: The results layout to look in.
        paradigm: The paradigm.
        requested: An explicit `config_id`. Required when the paradigm has
            several reportable configurations.
        selection: A filter (study, field conditions) that narrows the
            reportable configurations, for example to the one left unnamed.

    Returns:
        The `config_id` to use, or None if the paradigm has nothing to report.

    Raises:
        ValueError: If `requested` is not reportable, or the paradigm has
            several reportable configurations and none was requested.
    """
    reportable = sorted(
        set(selected_configurations(layout, paradigm, "val", selection))
        & set(layout.configs_with_metrics(paradigm, "test"))
    )
    if requested is not None:
        if requested not in reportable:
            raise ValueError(
                f"Configuration {requested!r} of {Paradigm(paradigm).value} has "
                f"no validation and test results; available: {reportable}."
            )
        return requested
    if len(reportable) > 1:
        raise ValueError(
            f"{Paradigm(paradigm).value} has several configurations with results "
            f"({reportable}); name the configuration to report."
        )
    return reportable[0] if reportable else None


def build_comparative_report(
    test_results: Mapping[str, Mapping[str, Any]],
    val_results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Builds the comparison of paradigms from their saved results.

    Args:
        test_results: Mapping of paradigm name (a `Paradigm` value) to its
            test-cohort results payload.
        val_results: Mapping of the same paradigm names to their
            validation-cohort results payloads. Select a run, and are reported
            as the development cohort.

    Returns:
        A dictionary with `metadata` (the selection rule and the run selected
        per paradigm), `comparisons`, `ensemble`, and `chance_reference`.
        `comparisons` has one entry per cohort, `test` and `validation`.
        Within a cohort, each metric holds `paradigms` (per paradigm: `mean`
        and `std` over every run, `seed_std` and `fold_std` from
        `spread_by_seed_and_fold`, and on `test` also
        `selected_on_validation`, the test value of the selected run) and
        `delta_pct_of_means` (percentage change of the means, for every pair
        with both paradigms present). `ensemble` has, per paradigm, the test
        metrics of each seed's mean fold-model prediction (`fold_ensemble`).
        `chance_reference` has, per cohort, the majority-class accuracy of
        each fold's cohort and each paradigm's count of collapsed runs, in
        total and per fold.

    Raises:
        ValueError: If there are no paradigms, validation and test cover
            different paradigms or describe different configurations of one
            paradigm, a payload is marked with the wrong cohort, the paradigms
            were trained on different splits or scored on different labels
            within a fold, a run selected on validation is absent from the
            test results, or a seed lacks a fold on test.
    """
    if not test_results:
        raise ValueError("No paradigms to report.")
    if set(test_results) != set(val_results):
        raise ValueError(
            "Validation and test results cover different paradigms: "
            f"{sorted(val_results)} versus {sorted(test_results)}."
        )
    for name, payload in test_results.items():
        require_cohort(name, payload, "test")
    for name, payload in val_results.items():
        require_cohort(name, payload, "val")
    for name in test_results:
        if (
            val_results[name]["configuration"]["config_id"]
            != test_results[name]["configuration"]["config_id"]
        ):
            raise ValueError(
                f"{name}: the validation and test results describe different "
                "configurations."
            )
    split_ids = {
        name: payload["configuration"]["spec"]["split_id"]
        for name, payload in test_results.items()
    }
    if len(set(split_ids.values())) > 1:
        raise ValueError(
            f"The paradigms were trained on different splits and cannot share a "
            f"report: {split_ids}."
        )

    selected_runs = {
        name: select_best_run(val_results[name]["individual_runs"])
        for name in test_results
    }
    selected_metrics = {
        name: _run_metrics(name, test_results[name], selected_runs[name])
        for name in test_results
    }

    chance_reference = {
        "test": _chance_reference(test_results),
        "validation": _chance_reference(val_results),
    }
    return {
        "metadata": {"selection": SELECTION_RULE, "selected_runs": selected_runs},
        "comparisons": {
            "test": _compare_cohort(test_results, selected_metrics),
            "validation": _compare_cohort(val_results),
        },
        "ensemble": {
            name: fold_ensemble(payload, REPORT_METRICS)
            for name, payload in test_results.items()
        },
        "chance_reference": chance_reference,
    }


def _chance_reference(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compares each paradigm with a model that has no skill, on one cohort.

    Each fold's validation cohort holds other patients, so the majority class
    is computed per fold (on test every fold gives the same value) and each
    run is compared with its own fold's.

    Args:
        results: Mapping of paradigm name to its results payload on one cohort.

    Returns:
        `majority_class_accuracy` per fold (keys are the fold numbers as
        strings) and, per paradigm, `collapsed_runs`: the counts of
        `count_collapsed_runs` in total and under `per_fold`.

    Raises:
        ValueError: If the paradigms were scored on different labels within a
            fold.
    """
    all_runs = [
        run for payload in results.values() for run in payload["individual_runs"]
    ]
    majority = {
        fold: majority_class_accuracy(runs)
        for fold, runs in runs_by_fold(all_runs).items()
    }
    collapsed: dict[str, Any] = {}
    for name, payload in results.items():
        per_fold = {
            str(fold): count_collapsed_runs(runs, majority[fold])
            for fold, runs in runs_by_fold(payload["individual_runs"]).items()
        }
        totals = {
            key: sum(counts[key] for counts in per_fold.values())
            for key in next(iter(per_fold.values()))
        }
        collapsed[name] = {**totals, "per_fold": per_fold}
    return {
        "majority_class_accuracy": {
            str(fold): value for fold, value in majority.items()
        },
        "collapsed_runs": collapsed,
    }


def _compare_cohort(
    results: Mapping[str, Mapping[str, Any]],
    selected_metrics: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compares the paradigms on the cohort their results were computed on.

    Args:
        results: Mapping of paradigm name to its results payload on one cohort.
        selected_metrics: Optional mapping of paradigm name to the metrics of
            its run selected on validation, on the same cohort as `results`.
            When given, each paradigm also reports `selected_on_validation`.

    Returns:
        For each metric, `paradigms` (per paradigm: `mean` and `std` over every
        run, `seed_std` and `fold_std`, and `selected_on_validation` if
        requested) and `delta_pct_of_means` (percentage change of the means,
        for every pair with both paradigms present).
    """
    spreads = {
        name: spread_by_seed_and_fold(payload["individual_runs"], REPORT_METRICS)
        for name, payload in results.items()
    }
    comparison: dict[str, Any] = {}
    for metric in REPORT_METRICS:
        paradigms = {}
        for name, payload in results.items():
            statistics = payload["aggregated_statistics"][metric]
            paradigms[name] = {
                "mean": float(statistics["mean"]),
                "std": float(statistics["std"]),
                **spreads[name][metric],
            }
            if selected_metrics is not None:
                paradigms[name]["selected_on_validation"] = float(
                    selected_metrics[name][metric]
                )
        comparison[metric] = {
            "paradigms": paradigms,
            "delta_pct_of_means": {
                f"{new}_vs_{base}": calculate_percentage_delta(
                    paradigms[base]["mean"], paradigms[new]["mean"]
                )
                for new, base in DELTA_PAIRS
                if new in paradigms and base in paradigms
            },
        }
    return comparison


def require_cohort(name: str, payload: Mapping[str, Any], expected: str) -> None:
    """Raises if a results payload was not computed on the expected cohort.

    Args:
        name: Paradigm or configuration, for the error message.
        payload: Results payload with a `cohort` marker.
        expected: The cohort the payload must carry.

    Raises:
        ValueError: If the marker is missing or different.
    """
    if payload.get("cohort") != expected:
        raise ValueError(
            f"{name}: expected a {expected!r} cohort payload, "
            f"got cohort {payload.get('cohort')!r}."
        )


def _run_metrics(
    name: str, payload: Mapping[str, Any], run_id: str
) -> Mapping[str, Any]:
    """Finds one run's metrics in a results payload.

    Args:
        name: Paradigm name, for the error message.
        payload: Results payload with `individual_runs`.
        run_id: The run to find.

    Returns:
        The metrics entry of the run.

    Raises:
        ValueError: If the payload has no such run.
    """
    for run in payload["individual_runs"]:
        if run["run_id"] == run_id:
            return run
    raise ValueError(
        f"{name}: run {run_id!r} selected on validation is not in the test results."
    )
