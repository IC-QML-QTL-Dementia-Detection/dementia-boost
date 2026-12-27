"""Statistics over the runs of a configuration, beyond the mean and spread.

Each function reads run entries as the results files store them (the
`individual_runs` of a `{val,test}_results.json`), so the numbers are computed
from the same files as the report and regenerated with every evaluation.

- `majority_class_accuracy`: the accuracy of always answering the most frequent
  class of the cohort, the reference for "no skill".
- `count_collapsed_runs`: runs that predict a single class, or score at or
  below that reference, and runs whose output is the same for every slice.
- `compare_paired`: two configurations compared seed by seed, each seed's
  metric averaged over its folds first (Wilcoxon signed-rank test,
  Hodges-Lehmann estimate with an interval, Holm-adjusted p-values over the
  metrics); `compare_with_reference` compares many configurations with one
  reference, Holm-adjusted over every (configuration, metric) test. Seeds are
  read from the runs with `seeds_of_runs`;
  `share_initial_weights` says whether one seed gave both configurations the
  same initial weights, which is what makes the pairing informative.
- `bootstrap_patients`: metrics per patient (the mean probability of each
  patient's slices, per seed, pooled over the folds) and a class-stratified
  bootstrap over the patients, for one configuration or the paired difference
  of two. Unlike the seed spread, it measures how the numbers would move with
  other patients of the same kind.
- `spread_by_seed_and_fold`: the spread across seeds and the spread across
  folds of a metric, reported next to each other.
- `seed_interval`: the mean of a metric over the seeds (each averaged over its
  folds) with a t interval, the seed interval of the results table.
- `fold_ensemble`: on test, the metrics of each seed's mean fold-model
  prediction, summarised over the seeds.
- `fold_seed_matrix`: one metric of every run laid out by seed and fold, with
  the mean of each seed and of each fold, for the fold by seed figure.
"""

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import asdict
from typing import Any, cast

import numpy as np
from scipy.stats import norm, rankdata, wilcoxon
from scipy.stats import t as t_distribution

from dementia_boost.telemetry.metrics import MetricsAnalyzer

CONFIDENCE: float = 0.95
DEFAULT_RESAMPLES: int = 2_000
THRESHOLD: float = 0.5
# Largest spread of a run's probabilities that still counts as one output. Far
# below any difference a working head makes between slices, and above the
# float32 noise of a head that outputs the same logit for every slice.
CONSTANT_TOLERANCE: float = 1e-6

# The stored accuracy of an all-majority run and `majority_class_accuracy` are
# the same ratio computed two ways; they may differ in the last bit.
_ROUNDING: float = 1e-12


def majority_class_accuracy(runs: Sequence[Mapping[str, Any]]) -> float:
    """Computes the accuracy of always answering the most frequent class.

    Args:
        runs: Run entries with `y_true`, all scored on the same cohort.

    Returns:
        The share of the most frequent label.

    Raises:
        ValueError: If there are no runs, or the runs were scored on different
            labels (so they were not evaluated on the same slices).
    """
    if not runs:
        raise ValueError("No runs to read the labels from.")
    labels = list(runs[0]["y_true"])
    if any(list(run["y_true"]) != labels for run in runs):
        raise ValueError(
            "The runs were scored on different labels, so they were not "
            "evaluated on the same cohort."
        )
    positives = sum(labels) / len(labels)
    return max(positives, 1.0 - positives)


def count_collapsed_runs(
    runs: Sequence[Mapping[str, Any]], majority: float
) -> dict[str, int]:
    """Counts the runs that learned nothing usable.

    Read from each run's confusion matrix `[[TN, FP], [FN, TP]]` (scikit-learn's
    order, positive class 1 = Demented) at the 0.5 threshold, and from its
    probabilities. A run predicts a single class in one of two ways: its
    outputs vary but all fall on one side of the threshold, or its output is
    the same for every slice (for example a head whose hidden units are all
    inactive); `constant_output` counts the second kind.

    Args:
        runs: Run entries with `confusion_matrix`, `accuracy`, and `y_prob`.
        majority: The majority-class accuracy of the cohort.

    Returns:
        `runs` (how many), `only_negative` (every slice predicted Nondemented),
        `only_positive` (every slice predicted Demented), `recall_zero` (no
        Demented slice found, which includes `only_negative`),
        `at_or_below_majority` (accuracy no better than always answering the
        most frequent class), and `constant_output` (probabilities spread by
        at most `CONSTANT_TOLERANCE`, which implies a single class).
    """
    counts = {
        "runs": len(runs),
        "only_negative": 0,
        "only_positive": 0,
        "recall_zero": 0,
        "at_or_below_majority": 0,
        "constant_output": 0,
    }
    for run in runs:
        (true_negative, false_positive), (false_negative, true_positive) = run[
            "confusion_matrix"
        ]
        if true_positive + false_positive == 0:
            counts["only_negative"] += 1
        if true_negative + false_negative == 0:
            counts["only_positive"] += 1
        if true_positive == 0 and false_negative > 0:
            counts["recall_zero"] += 1
        if run["accuracy"] <= majority + _ROUNDING:
            counts["at_or_below_majority"] += 1
        if np.ptp(run["y_prob"]) <= CONSTANT_TOLERANCE:
            counts["constant_output"] += 1
    return counts


def seeds_of_runs(payload: Mapping[str, Any]) -> dict[str, int]:
    """Reads the seed of every run in a results payload.

    The evaluation records each run's seed next to its metrics, so nothing is
    parsed or reconstructed.

    Args:
        payload: A results payload with `individual_runs`.

    Returns:
        Mapping of run ID to its seed.

    Raises:
        ValueError: If a run has no recorded seed (results written before the
            evaluation recorded it; evaluate again).
    """
    runs = payload["individual_runs"]
    missing = sorted(run["run_id"] for run in runs if run.get("seed") is None)
    if missing:
        raise ValueError(
            f"Runs {missing} of configuration "
            f"{payload['configuration']['config_id']!r} have no recorded seed; "
            "evaluate the configuration again."
        )
    return {run["run_id"]: run["seed"] for run in runs}


def runs_by_fold(
    runs: Sequence[Mapping[str, Any]],
) -> dict[int | None, list[Mapping[str, Any]]]:
    """Groups run entries by their fold, in run order within each fold.

    Args:
        runs: Run entries with `fold` (None for results without folds).

    Returns:
        Mapping of fold to its runs, folds ascending (None first).
    """
    grouped: dict[int | None, list[Mapping[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(run.get("fold"), []).append(run)
    return dict(
        sorted(grouped.items(), key=lambda item: (item[0] is not None, item[0]))
    )


def complete_seeds(payload: Mapping[str, Any]) -> dict[int, list[Mapping[str, Any]]]:
    """Groups the runs of a payload by seed, keeping seeds that ran every fold.

    A seed's fold average is only comparable with another's when both cover
    the same folds, so a seed missing a fold of the payload is left out.

    Args:
        payload: A results payload whose runs record their seed and fold.

    Returns:
        Mapping of seed to its runs, one per fold in fold order, seeds
        ascending; only seeds with every fold of the payload.

    Raises:
        ValueError: If a run has no recorded seed, or a seed ran a fold twice.
    """
    seeds = seeds_of_runs(payload)
    folds = set(runs_by_fold(payload["individual_runs"]))
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for run in payload["individual_runs"]:
        grouped.setdefault(seeds[run["run_id"]], []).append(run)
    complete = {}
    for seed in sorted(grouped):
        seed_folds = [run.get("fold") for run in grouped[seed]]
        if len(set(seed_folds)) != len(seed_folds):
            raise ValueError(f"Seed {seed} has more than one run of a fold.")
        if set(seed_folds) == folds:
            complete[seed] = sorted(
                grouped[seed],
                key=lambda run: (run.get("fold") is not None, run.get("fold")),
            )
    return complete


def spread_by_seed_and_fold(
    runs: Sequence[Mapping[str, Any]], metrics: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Separates the spread of a metric into its seed and fold parts.

    Args:
        runs: Run entries with `seed`, `fold`, and the metrics.
        metrics: Names of the metrics.

    Returns:
        Per metric, `seed_std` (standard deviation over the seeds of each
        seed's mean over its folds) and `fold_std` (standard deviation over
        the folds of each fold's mean over its seeds); 0 with a single seed or
        fold.
    """
    spread: dict[str, dict[str, float]] = {}
    for metric in metrics:
        by_seed: dict[Any, list[float]] = {}
        by_fold: dict[Any, list[float]] = {}
        for run in runs:
            by_seed.setdefault(run.get("seed"), []).append(float(run[metric]))
            by_fold.setdefault(run.get("fold"), []).append(float(run[metric]))
        spread[metric] = {
            "seed_std": float(np.std([np.mean(v) for v in by_seed.values()])),
            "fold_std": float(np.std([np.mean(v) for v in by_fold.values()])),
        }
    return spread


def seed_interval(payload: Mapping[str, Any], metrics: Sequence[str]) -> dict[str, Any]:
    """Estimates a configuration's mean metric with an interval over the seeds.

    Each seed's metric is averaged over its folds first: every configuration
    runs on the same folds, so the folds are a shared part of the design, and
    the seeds are the independent replicates. The interval is the Student t
    interval of the mean of those seed values, clipped to `[0, 1]`, the range
    of every metric (with few seeds the t interval can reach past it). It
    measures seed noise only, on these patients and folds;
    `bootstrap_patients` measures patient noise.

    Args:
        payload: A results payload whose runs record seed and fold.
        metrics: Names of metrics that lie in `[0, 1]`.

    Returns:
        `seeds` (the seeds that ran every fold) and per metric the `mean` of
        the seed values and the `CONFIDENCE` `interval` `(low, high)`, which
        is `(nan, nan)` with fewer than two seeds.

    Raises:
        ValueError: If a run has no recorded seed, or a seed ran a fold twice.
    """
    seed_values = seed_means(payload, metrics)
    summary: dict[str, Any] = {"seeds": len(seed_values)}
    for metric in metrics:
        values = np.array([seed[metric] for seed in seed_values.values()])
        mean = float(values.mean()) if len(values) else math.nan
        if len(values) < 2:
            summary[metric] = {"mean": mean, "interval": (math.nan, math.nan)}
            continue
        half_width = float(
            t_distribution.ppf(0.5 + CONFIDENCE / 2.0, len(values) - 1)
            * values.std(ddof=1)
            / math.sqrt(len(values))
        )
        summary[metric] = {
            "mean": mean,
            "interval": (max(0.0, mean - half_width), min(1.0, mean + half_width)),
        }
    return summary


def fold_ensemble(payload: Mapping[str, Any], metrics: Sequence[str]) -> dict[str, Any]:
    """Scores, per seed, the mean of the fold models' probabilities.

    Every fold model of a seed predicts the same test slices, so averaging
    their probabilities gives one ensemble prediction per seed without any
    training. The metric is computed per seed and summarised over the seeds.

    Args:
        payload: A test results payload whose runs record seed and fold.
        metrics: Names among accuracy, precision, recall, f1_score, and auc.

    Returns:
        `seeds` and `folds` (the counts) and per metric the `mean` and `std`
        (population) over the seeds.

    Raises:
        ValueError: If the payload is not from the test cohort, a seed lacks a
            fold, or the runs were not scored on the same slices.
    """
    labels, ensembles, folds = _ensemble_probabilities(payload)
    probabilities = np.array(list(ensembles.values()))
    values = _metrics_of_runs(labels, probabilities, metrics)
    return {
        "seeds": len(ensembles),
        "folds": folds,
        **{
            metric: {
                "mean": float(values[metric].mean()),
                "std": float(values[metric].std()),
            }
            for metric in metrics
        },
    }


def seed_ensemble(payload: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Scores one seed's fold ensemble: the mean of its fold models' outputs.

    The metrics have the definitions of `MetricsAnalyzer.calculate_metrics`,
    so the result reads like a single run's entry of a results file.

    Args:
        payload: A test results payload whose runs record seed and fold.
        seed: The seed, usually the one selected on validation.

    Returns:
        A run entry: `run_id` (naming the seed's ensemble), `seed`, `folds`
        (the count), every metric, `confusion_matrix`, `y_true` and `y_prob`.

    Raises:
        ValueError: If the payload is not from the test cohort, a seed lacks a
            fold, the runs were not scored on the same slices, or `seed` has
            no runs.
    """
    labels, ensembles, folds = _ensemble_probabilities(payload)
    if seed not in ensembles:
        raise ValueError(f"Seed {seed} has no runs among seeds {sorted(ensembles)}.")
    result = MetricsAnalyzer.calculate_metrics(
        f"seed {seed} ensemble of {folds} folds", labels, ensembles[seed]
    )
    return {**asdict(result), "seed": seed, "fold": None, "folds": folds}


def _ensemble_probabilities(
    payload: Mapping[str, Any],
) -> tuple[np.ndarray, dict[int, np.ndarray], int]:
    """Averages each seed's fold models' probabilities on the test slices.

    Every fold model of a seed predicts the same test slices, so the mean of
    their probabilities is one ensemble prediction per seed, with no training.

    Args:
        payload: A test results payload whose runs record seed and fold.

    Returns:
        The labels, the ensemble probabilities per seed, and the fold count.

    Raises:
        ValueError: If the payload is not from the test cohort, a seed lacks a
            fold, or the runs were not scored on the same slices.
    """
    if payload.get("cohort") != "test":
        raise ValueError("The fold ensemble is computed on the test cohort only.")
    runs = payload["individual_runs"]
    folds = set(runs_by_fold(runs))
    seeds = complete_seeds(payload)
    missing = sorted(set(seeds_of_runs(payload).values()) - set(seeds))
    if missing:
        raise ValueError(
            f"Seeds {missing} lack a fold of {sorted(folds, key=str)}; the "
            "ensemble needs every fold of every seed."
        )
    labels = np.asarray(runs[0]["y_true"])
    if any(not np.array_equal(run["y_true"], labels) for run in runs):
        raise ValueError("The runs were not scored on the same test slices.")
    ensembles = {
        seed: np.mean([run["y_prob"] for run in seed_runs], axis=0)
        for seed, seed_runs in seeds.items()
    }
    return labels, ensembles, len(folds)


def share_initial_weights(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Says whether one seed gives two configurations the same initial weights.

    The weights are drawn in a fixed order, so the same seed gives the same
    draws when the heads have the same parameters: same paradigm, qubits,
    layers, and Ansatz, or the same classical head and width. The embedding
    and the learning rates do not change the shapes.

    Args:
        first: Serialised spec of the first configuration (a results file's
            `configuration.spec`, or `RunSpec.to_dict()`).
        second: Serialised spec of the second configuration.

    Returns:
        True if seed `s` starts both configurations from the same weights.
    """
    fields = ("paradigm", "n_qubits", "n_layers", "ansatz", "head", "hidden_features")
    return all(first.get(name) == second.get(name) for name in fields)


def holm_adjust[K: Hashable](p_values: Mapping[K, float]) -> dict[K, float]:
    """Adjusts p-values for several comparisons with Holm's step-down method.

    Args:
        p_values: Mapping of test name (any hashable key) to its p-value.

    Returns:
        Mapping of test name to its adjusted p-value, never below the raw one
        and at most 1.
    """
    ordered = sorted(p_values, key=lambda name: p_values[name])
    adjusted: dict[K, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def _hodges_lehmann(differences: np.ndarray) -> tuple[float, tuple[float, float]]:
    """Estimates the centre of paired differences, with a confidence interval.

    The estimate is the median of the Walsh averages `(d_i + d_j) / 2` for
    `i <= j`; the interval takes the order statistics of the Walsh averages
    that match the Wilcoxon signed-rank test, with the normal approximation of
    its critical value.

    Args:
        differences: The paired differences.

    Returns:
        The estimate and the `CONFIDENCE` interval.
    """
    n = len(differences)
    i, j = np.triu_indices(n)
    walsh = np.sort((differences[i] + differences[j]) / 2.0)
    total = len(walsh)
    spread = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    critical = norm.ppf(0.5 + CONFIDENCE / 2.0)
    lower = max(0, math.floor(n * (n + 1) / 4.0 - critical * spread))
    return float(np.median(walsh)), (
        float(walsh[lower]),
        float(walsh[total - 1 - lower]),
    )


def compare_paired(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    metrics: Sequence[str],
) -> dict[str, Any]:
    """Compares two configurations seed by seed on one cohort.

    Each seed's metric is first averaged over its folds, and the seeds are
    then paired: the runs of one seed on different folds share the seed but
    not the patients, so pairing every (fold, seed) separately would count one
    seed several times. Only seeds that ran every fold of the payload are
    used. For every seed both configurations have, the difference
    `first - second` of each fold-averaged metric is formed. Per metric the
    result gives the number of seeds where the first configuration is higher
    (wins), lower (losses), or equal (ties), the median difference, the
    Hodges-Lehmann estimate with its interval, and the Wilcoxon signed-rank
    p-value (ties dropped), raw and Holm-adjusted over the metrics.

    Args:
        first: Results payload of the first configuration.
        second: Results payload of the second configuration.
        metrics: Names of the metrics to compare.

    Returns:
        `cohort`, `folds` (how many each seed is averaged over), `pairs`
        (shared complete seeds) and `seeds` (those seeds, ascending),
        `only_first` and `only_second` (complete seeds on one side only),
        `same_initial_weights` (see `share_initial_weights`), and `metrics`
        (per metric, the statistics above and `differences`, one per seed of
        `seeds`).

    Raises:
        ValueError: If the payloads are of different cohorts or splits, cover
            different folds, or share no complete seed.
    """
    if first["cohort"] != second["cohort"]:
        raise ValueError(
            f"Cannot pair a {first['cohort']!r} with a {second['cohort']!r} result."
        )
    first_spec = first["configuration"]["spec"]
    second_spec = second["configuration"]["spec"]
    if first_spec["split_id"] != second_spec["split_id"]:
        raise ValueError(
            "The configurations were trained on different splits: "
            f"{first_spec['split_id']} and {second_spec['split_id']}."
        )

    first_folds = set(runs_by_fold(first["individual_runs"]))
    second_folds = set(runs_by_fold(second["individual_runs"]))
    if first_folds != second_folds:
        raise ValueError(
            "The configurations cover different folds: "
            f"{sorted(first_folds, key=str)} and {sorted(second_folds, key=str)}."
        )
    first_seeds = seed_means(first, metrics)
    second_seeds = seed_means(second, metrics)
    shared = sorted(set(first_seeds) & set(second_seeds))
    if not shared:
        raise ValueError("The two configurations share no seed to pair.")

    compared: dict[str, dict[str, Any]] = {}
    for metric in metrics:
        differences = np.array(
            [first_seeds[s][metric] - second_seeds[s][metric] for s in shared],
            dtype=float,
        )
        estimate, interval = _hodges_lehmann(differences)
        nonzero = differences[differences != 0.0]
        if len(nonzero) == 0:
            statistic, p_value = 0.0, 1.0
        else:
            raw_statistic, raw_p_value = cast(tuple[float, float], wilcoxon(nonzero))
            statistic, p_value = float(raw_statistic), float(raw_p_value)
        compared[metric] = {
            "differences": differences.tolist(),
            "wins": int((differences > 0).sum()),
            "losses": int((differences < 0).sum()),
            "ties": int((differences == 0).sum()),
            "median_difference": float(np.median(differences)),
            "hodges_lehmann": estimate,
            "interval": interval,
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
        }
    adjusted = holm_adjust({name: compared[name]["p_value"] for name in compared})
    for name, value in adjusted.items():
        compared[name]["p_value_holm"] = value

    return {
        "cohort": first["cohort"],
        "folds": len(first_folds),
        "pairs": len(shared),
        "seeds": shared,
        "only_first": len(first_seeds) - len(shared),
        "only_second": len(second_seeds) - len(shared),
        "same_initial_weights": share_initial_weights(first_spec, second_spec),
        "metrics": compared,
    }


def compare_with_reference(
    reference: Mapping[str, Any],
    candidates: Mapping[str, Mapping[str, Any]],
    metrics: Sequence[str],
) -> dict[str, Any]:
    """Compares every candidate configuration with one reference, seed by seed.

    Each candidate is compared with `compare_paired(candidate, reference)`, so
    a positive difference means the candidate is higher. The p-values are then
    Holm-adjusted over the whole family, every (candidate, metric) test of the
    cohort, since a conclusion about which cells differ from the reference is
    drawn from all of them together.

    Args:
        reference: Results payload of the reference configuration.
        candidates: Mapping of `config_id` to the results payload of each
            candidate, on the same cohort.
        metrics: Names of the metrics to compare.

    Returns:
        `cohort`, `reference` (its `config_id`), `family` (the number of tests
        the adjustment covers), and `candidates`: per `config_id`, the
        `compare_paired` result, whose `p_value_holm` is adjusted over the
        family instead of over the candidate's own metrics.

    Raises:
        ValueError: If there is no candidate, the reference is among the
            candidates, or a candidate cannot be paired with the reference
            (the message names it).
    """
    reference_id = reference["configuration"]["config_id"]
    if not candidates:
        raise ValueError("No configuration to compare with the reference.")
    if reference_id in candidates:
        raise ValueError(f"The reference {reference_id} is among the candidates.")

    compared: dict[str, dict[str, Any]] = {}
    for configuration, payload in candidates.items():
        try:
            compared[configuration] = compare_paired(payload, reference, metrics)
        except ValueError as error:
            raise ValueError(f"{configuration}: {error}") from error

    adjusted = holm_adjust(
        {
            (configuration, metric): result["metrics"][metric]["p_value"]
            for configuration, result in compared.items()
            for metric in metrics
        }
    )
    for (configuration, metric), value in adjusted.items():
        compared[configuration]["metrics"][metric]["p_value_holm"] = value
    return {
        "cohort": reference["cohort"],
        "reference": reference_id,
        "family": len(adjusted),
        "candidates": compared,
    }


def patient_probabilities(
    payload: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Turns each seed's slice predictions into one prediction per patient.

    Within a run, a patient's probability is the mean of the probabilities of
    its slices; its label is the label of its slices, which is constant per
    subject. A seed's probability for a patient is the mean over the seed's
    runs that saw the patient: on test, every fold model of the seed (a
    patient-level ensemble); on validation, the one fold that validated the
    patient, so the seed's row covers every non-test patient once. Only seeds
    that ran every fold of the payload are used.

    Args:
        payload: A results payload with `individual_runs` (each recording its
            seed and fold) and `fold_subject_ids` or `subject_ids`.

    Returns:
        The patients (sorted Subject IDs), their labels of shape
        `(n_patients,)`, and the probabilities of shape
        `(n_seeds, n_patients)`, seeds ascending.

    Raises:
        ValueError: If the payload has no subject IDs (it was evaluated before
            they were recorded), a run's subjects and labels disagree in
            length, no seed ran every fold, or a patient carries two labels.
    """
    seeds = complete_seeds(payload)
    if not seeds:
        raise ValueError("No seed of these results ran every fold.")
    per_seed: list[dict[str, list[float]]] = []
    patient_labels: dict[str, int] = {}
    for runs in seeds.values():
        collected: dict[str, list[float]] = {}
        for run in runs:
            subjects = _subjects_of_run(payload, run)
            if len(subjects) != len(run["y_true"]):
                raise ValueError(
                    f"Run {run['run_id']} has {len(run['y_true'])} slices but "
                    f"{len(subjects)} subjects."
                )
            by_patient: dict[str, list[float]] = {}
            for subject, label, probability in zip(
                subjects, run["y_true"], run["y_prob"], strict=True
            ):
                if patient_labels.setdefault(subject, int(label)) != int(label):
                    raise ValueError(f"Patient {subject} has slices with two labels.")
                by_patient.setdefault(subject, []).append(float(probability))
            for subject, values in by_patient.items():
                collected.setdefault(subject, []).append(float(np.mean(values)))
        per_seed.append(collected)

    patients = sorted(patient_labels)
    if any(set(row) != set(patients) for row in per_seed):
        raise ValueError("The seeds did not see the same patients.")
    probabilities = np.array(
        [[float(np.mean(row[patient])) for patient in patients] for row in per_seed]
    )
    labels = np.array([patient_labels[patient] for patient in patients], dtype=int)
    return patients, labels, probabilities


def _subjects_of_run(payload: Mapping[str, Any], run: Mapping[str, Any]) -> list[str]:
    """Returns the subject of each slice a run was scored on.

    Args:
        payload: A results payload.
        run: One of its runs.

    Returns:
        The run's fold's subject list, or the shared list.

    Raises:
        ValueError: If the payload has no subject IDs for the run.
    """
    by_fold = payload.get("fold_subject_ids")
    if by_fold is not None and str(run.get("fold")) in by_fold:
        return list(by_fold[str(run.get("fold"))])
    if payload.get("subject_ids") is not None:
        return list(payload["subject_ids"])
    raise ValueError(
        "These results have no subject IDs; re-run the evaluation script so "
        "they are recorded."
    )


def stratified_resamples(labels: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """Draws patients with replacement, separately within each class.

    Every resample keeps the class counts of the cohort, so both classes are
    always present and AUC-ROC is always defined.

    Args:
        labels: Patient labels of shape `(n_patients,)`.
        n_resamples: Number of resamples.
        seed: Seed of the generator.

    Returns:
        Patient indices of shape `(n_resamples, n_patients)`: the negative
        patients first, then the positive ones.

    Raises:
        ValueError: If a class has no patient.
    """
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    if len(negative) == 0 or len(positive) == 0:
        raise ValueError("Both classes need at least one patient to resample.")
    generator = np.random.default_rng(seed)
    return np.concatenate(
        [
            generator.choice(negative, (n_resamples, len(negative))),
            generator.choice(positive, (n_resamples, len(positive))),
        ],
        axis=1,
    )


def _metrics_of_runs(
    labels: np.ndarray, probabilities: np.ndarray, metrics: Sequence[str]
) -> dict[str, np.ndarray]:
    """Computes classification metrics for many runs at once.

    The same definitions as `MetricsAnalyzer.calculate_metrics`: positive when
    the probability is at least `THRESHOLD`, a ratio with a zero denominator is
    0, and AUC-ROC is the Mann-Whitney statistic with average ranks for ties.

    Args:
        labels: Labels of shape `(n,)`, both classes present.
        probabilities: Probabilities of shape `(n_runs, n)`.
        metrics: Names among accuracy, precision, recall, f1_score, and auc.

    Returns:
        Mapping of metric name to its value per run, shape `(n_runs,)`.
    """
    positive = labels == 1
    predicted = probabilities >= THRESHOLD
    true_positive = (predicted & positive).sum(axis=1)
    false_positive = (predicted & ~positive).sum(axis=1)
    false_negative = (~predicted & positive).sum(axis=1)
    true_negative = (~predicted & ~positive).sum(axis=1)

    def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        """Divides, giving 0 where the denominator is 0."""
        return np.divide(
            numerator,
            denominator,
            out=np.zeros(len(numerator)),
            where=denominator > 0,
        )

    n_positive = int(positive.sum())
    n_negative = len(labels) - n_positive
    ranks = rankdata(probabilities, axis=1)
    values = {
        "accuracy": (true_positive + true_negative) / len(labels),
        "precision": ratio(true_positive, true_positive + false_positive),
        "recall": ratio(true_positive, true_positive + false_negative),
        "f1_score": ratio(
            2 * true_positive, 2 * true_positive + false_positive + false_negative
        ),
        "auc": (ranks[:, positive].sum(axis=1) - n_positive * (n_positive + 1) / 2)
        / (n_positive * n_negative),
    }
    return {metric: values[metric] for metric in metrics}


def _interval(values: np.ndarray) -> tuple[float, float]:
    """Returns the central `CONFIDENCE` percentile interval of the values."""
    tail = (1.0 - CONFIDENCE) / 2.0 * 100.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)


def bootstrap_patients(
    payload: Mapping[str, Any],
    metrics: Sequence[str],
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    other: Mapping[str, Any] | None = None,
    keep_resamples: bool = False,
) -> dict[str, Any]:
    """Measures patient-level metrics and their spread over patients.

    For every seed the slice probabilities are turned into one probability per
    patient (`patient_probabilities`: on test the seed's fold models are
    averaged, on validation every non-test patient comes from the fold that
    validated it), the metric is computed over the patients, and the seeds are
    averaged: the seed-mean patient-level metric. The patients are then
    resampled with replacement within each class, and the same seed-mean is
    computed on every resample. With `other`, both configurations are scored on
    the same resamples, which gives an interval for their difference.

    Args:
        payload: Results payload of the configuration, with subject IDs.
        metrics: Names of the metrics to compute.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the resampling, so intervals are reproducible.
        other: Optional results payload of a second configuration, scored on
            the same patients.
        keep_resamples: Whether each `difference` entry also lists its value
            on every resample (`resamples`), for a figure of the distribution.

    Returns:
        `patients` and `resamples` (the counts), `first` (per metric, `value`
        on all patients and the `CONFIDENCE` `interval` over resamples) and,
        with `other`, `second` and `difference` (`first - second`) in the same
        form.

    Raises:
        ValueError: If a payload has no subject IDs, or the two payloads were
            scored on different patients or labels.
    """
    patients, labels, probabilities = patient_probabilities(payload)
    resamples = stratified_resamples(labels, n_resamples, seed)
    sides = {"first": probabilities}
    if other is not None:
        other_patients, other_labels, other_probabilities = patient_probabilities(other)
        if other_patients != patients or not np.array_equal(other_labels, labels):
            raise ValueError(
                "The two configurations were scored on different patients."
            )
        sides["second"] = other_probabilities

    summary: dict[str, Any] = {"patients": len(patients), "resamples": n_resamples}
    distributions: dict[str, dict[str, np.ndarray]] = {}
    for side, side_probabilities in sides.items():
        point = _metrics_of_runs(labels, side_probabilities, metrics)
        distributions[side] = {
            metric: np.array(
                [
                    _metrics_of_runs(
                        labels[row], side_probabilities[:, row], (metric,)
                    )[metric].mean()
                    for row in resamples
                ]
            )
            for metric in metrics
        }
        summary[side] = {
            metric: {
                "value": float(point[metric].mean()),
                "interval": _interval(distributions[side][metric]),
            }
            for metric in metrics
        }
    if other is not None:
        summary["difference"] = {}
        for metric in metrics:
            resampled = distributions["first"][metric] - distributions["second"][metric]
            summary["difference"][metric] = {
                "value": summary["first"][metric]["value"]
                - summary["second"][metric]["value"],
                "interval": _interval(resampled),
            }
            if keep_resamples:
                summary["difference"][metric]["resamples"] = resampled.tolist()
    return summary


def seed_means(
    payload: Mapping[str, Any], metrics: Sequence[str]
) -> dict[int, dict[str, float]]:
    """Averages each complete seed's metrics over its folds.

    These are the values the seed interval and the paired comparison are
    computed from, one per seed.

    Args:
        payload: A results payload whose runs record seed and fold.
        metrics: Names of the metrics.

    Returns:
        Mapping of seed to its fold-averaged metrics, for the seeds that ran
        every fold of the payload.
    """
    return {
        seed: {
            metric: float(np.mean([float(run[metric]) for run in runs]))
            for metric in metrics
        }
        for seed, runs in complete_seeds(payload).items()
    }


def fold_seed_matrix(payload: Mapping[str, Any], metric: str) -> dict[str, Any]:
    """Lays one metric of every run of a configuration out by seed and fold.

    Args:
        payload: A results payload whose runs record seed and fold.
        metric: Name of the metric.

    Returns:
        `seeds` and `folds` (ascending lists), `values` (array of seeds by
        folds, NaN where a seed did not run a fold), `seed_means` (each
        seed's mean over its folds, NaN for a seed missing a fold, as
        `seed_means` leaves it out), and `fold_means` (each fold's mean over
        the seeds that ran it).

    Raises:
        ValueError: If a run has no recorded seed, or a seed ran a fold twice.
    """
    runs = payload["individual_runs"]
    seed_of = seeds_of_runs(payload)
    seeds = sorted(set(seed_of.values()))
    folds = sorted({run["fold"] for run in runs})
    values = np.full((len(seeds), len(folds)), np.nan)
    for run in runs:
        row, column = seeds.index(seed_of[run["run_id"]]), folds.index(run["fold"])
        if not np.isnan(values[row, column]):
            raise ValueError(
                f"Seed {seeds[row]} has more than one run of fold {folds[column]}."
            )
        values[row, column] = float(run[metric])
    complete = seed_means(payload, (metric,))
    return {
        "seeds": seeds,
        "folds": folds,
        "values": values,
        "seed_means": np.array(
            [complete[seed][metric] if seed in complete else np.nan for seed in seeds]
        ),
        "fold_means": np.nanmean(values, axis=0),
    }
