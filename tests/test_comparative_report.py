"""Unit tests for the comparative report across paradigms.

Regression coverage
-------------------
- The report ranked "best" runs by test metrics, so the headline numbers were
  chosen on the same cohort they were reported on.
- The selected seed's test value must come from its own fold models'
  predictions on test, not from another seed.
"""

import json
from pathlib import Path

import pytest
from conftest import build_spec

from dementia_boost.core.identity import config_id
from dementia_boost.core.layout import ResultsLayout, config_payload
from dementia_boost.telemetry.catalog import ConfigurationFilter, parse_where
from dementia_boost.telemetry.report import (
    build_comparative_report,
    calculate_percentage_delta,
    resolve_configuration,
)

_METRICS = ("accuracy", "precision", "recall", "f1_score", "auc")
_LABELS = [0, 0, 0, 1, 1]


def _payload(
    cohort: str,
    runs: dict[str, dict[str, float]],
    split_id: str = "split_a",
    config: str = "config_a",
) -> dict:
    """Builds a results payload as `save_to_json` writes it.

    Args:
        cohort: Cohort marker of the payload.
        runs: Mapping of run ID to its metrics; missing metrics default to 0.5,
            `log_loss` to 0.7, the labels to `_LABELS`, the probabilities to
            values that vary, the confusion matrix to a run that predicts both
            classes, the seed to the run's position, and the fold to 0.
        split_id: Split the configuration was trained on.
        config: Configuration ID the results belong to.

    Returns:
        A payload with `cohort`, `configuration`, `individual_runs`, and
        mean/std statistics.
    """
    individual = [
        {
            "run_id": run_id,
            "seed": position,
            "fold": 0,
            "log_loss": 0.7,
            "y_true": _LABELS,
            "y_prob": [0.2, 0.6, 0.3, 0.4, 0.7],
            "confusion_matrix": [[2, 1], [1, 1]],
            **{name: 0.5 for name in _METRICS},
            **metrics,
        }
        for position, (run_id, metrics) in enumerate(runs.items())
    ]
    stats = {}
    for name in _METRICS:
        values = [run[name] for run in individual]
        mean = sum(values) / len(values)
        std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        stats[name] = {"mean": mean, "std": std}
    return {
        "cohort": cohort,
        "configuration": {
            "config_id": config,
            "label": "test configuration",
            "spec": {"split_id": split_id},
        },
        "aggregated_statistics": stats,
        "individual_runs": individual,
    }


def _paradigm(
    val_runs: dict,
    test_runs: dict | None = None,
    split_id: str = "split_a",
    config: str = "config_a",
) -> tuple[dict, dict]:
    """Returns the (val, test) payload pair of one paradigm."""
    return (
        _payload("val", val_runs, split_id, config),
        _payload("test", test_runs or val_runs, split_id, config),
    )


def _report(**paradigms: tuple[dict, dict]) -> dict:
    """Builds a report from `name=(val, test)` pairs."""
    return build_comparative_report(
        test_results={name: test for name, (_, test) in paradigms.items()},
        val_results={name: val for name, (val, _) in paradigms.items()},
    )


class TestSelectedSeed:
    """Validates that the shown seed is chosen on validation, not on test."""

    def test_selected_seed_follows_validation_not_test(self) -> None:
        """The seed with the best validation AUC is shown, scored on test from
        its own predictions (AUC 4/6), not from the better seed on test."""
        val = {"a": {"auc": 0.60}, "b": {"auc": 0.90}}
        test = {
            "a": {"y_prob": [0.1, 0.2, 0.3, 0.8, 0.9]},
            "b": {"y_prob": [0.9, 0.1, 0.2, 0.3, 0.4]},
        }

        report = _report(baseline=_paradigm(val, test))

        assert report["metadata"]["selected_seeds"] == {"baseline": 1}
        shown = report["comparisons"]["test"]["auc"]["paradigms"]["baseline"]
        assert shown["selected_seed_ensemble"] == pytest.approx(4 / 6)

    def test_swapping_test_metrics_does_not_change_the_selection(self) -> None:
        """Only validation metrics decide which seed is selected."""
        val = {"a": {"auc": 0.60}, "b": {"auc": 0.90}}
        first = _report(baseline=_paradigm(val, {"a": {"auc": 0.9}, "b": {"auc": 0.1}}))
        second = _report(
            baseline=_paradigm(val, {"a": {"auc": 0.1}, "b": {"auc": 0.9}})
        )

        assert (
            first["metadata"]["selected_seeds"] == second["metadata"]["selected_seeds"]
        )


class TestChanceReference:
    """Validates the majority-class reference and the collapsed-run counts."""

    def test_counts_and_majority_class_per_cohort_test_first(self) -> None:
        """Each cohort reports the majority-class accuracy of its labels and,
        per paradigm, the runs that predict a single class and those whose
        output is constant; test comes first."""
        all_negative = {"confusion_matrix": [[3, 0], [2, 0]], "accuracy": 0.6}
        constant = {**all_negative, "y_prob": [0.3] * len(_LABELS)}
        val = {"a": {}, "b": all_negative}
        test = {"a": all_negative, "b": constant}

        reference = _report(ctl=_paradigm(val, test))["chance_reference"]

        assert list(reference) == ["test", "validation"]
        assert reference["test"]["majority_class_accuracy"] == {"0": pytest.approx(0.6)}
        assert reference["test"]["collapsed_runs"]["ctl"]["only_negative"] == 2
        assert reference["test"]["collapsed_runs"]["ctl"]["constant_output"] == 1
        assert reference["validation"]["collapsed_runs"]["ctl"]["only_negative"] == 1
        assert reference["validation"]["collapsed_runs"]["ctl"]["constant_output"] == 0

    def test_each_fold_has_its_own_majority_class_and_counts(self) -> None:
        """Validation folds hold other patients, so each run is compared with
        its own fold's majority class, and counts are given per fold and in
        total."""
        all_negative = {"confusion_matrix": [[3, 0], [2, 0]], "accuracy": 0.7}
        val = {
            "a": {"fold": 0, "accuracy": 0.8},
            "b": {**all_negative, "seed": 0, "fold": 1, "y_true": [0, 1, 1, 1, 1]},
        }

        reference = _report(ctl=_paradigm(val, {"a": {}}))["chance_reference"]

        validation = reference["validation"]
        assert validation["majority_class_accuracy"] == {
            "0": pytest.approx(0.6),
            "1": pytest.approx(0.8),
        }
        collapsed = validation["collapsed_runs"]["ctl"]
        assert collapsed["only_negative"] == 1
        assert collapsed["at_or_below_majority"] == 1
        assert collapsed["per_fold"]["1"]["only_negative"] == 1
        assert collapsed["per_fold"]["0"]["only_negative"] == 0

    def test_paradigms_scored_on_different_labels_are_refused(self) -> None:
        """All paradigms of one cohort must be scored on the same slices."""
        other_labels = {"a": {"y_true": [0, 1]}}
        with pytest.raises(ValueError, match="labels"):
            _report(
                ctl=_paradigm({"a": {}}),
                baseline=_paradigm({"a": {}}, other_labels),
            )


class TestHeadlineNumbers:
    """Validates that the report leads with mean and spread across seeds."""

    def test_mean_and_std_come_from_the_test_statistics(self) -> None:
        """Mean and std of every metric are those of the whole test sweep."""
        runs = {"a": {"auc": 0.6}, "b": {"auc": 0.8}}

        report = _report(baseline=_paradigm({"a": {}, "b": {}}, runs))

        shown = report["comparisons"]["test"]["auc"]["paradigms"]["baseline"]
        assert shown["mean"] == pytest.approx(0.7)
        assert shown["std"] == pytest.approx(0.1)

    def test_spread_across_seeds_and_folds_is_shown(self) -> None:
        """Next to the overall spread the report separates the spread across
        folds from the spread across seeds."""
        runs = {
            "a": {"auc": 0.5, "seed": 0, "fold": 0},
            "b": {"auc": 0.7, "seed": 0, "fold": 1},
            "c": {"auc": 0.5, "seed": 1, "fold": 0},
            "d": {"auc": 0.7, "seed": 1, "fold": 1},
        }

        report = _report(baseline=_paradigm(runs))

        shown = report["comparisons"]["test"]["auc"]["paradigms"]["baseline"]
        assert shown["fold_std"] == pytest.approx(0.1)
        assert shown["seed_std"] == pytest.approx(0.0)

    def test_ensemble_of_the_fold_models_is_reported_on_test(self) -> None:
        """Each paradigm gets the test metrics of its per-seed fold ensemble."""
        runs = {
            "a": {"seed": 0, "fold": 0},
            "b": {"seed": 0, "fold": 1},
        }

        report = _report(baseline=_paradigm(runs))

        ensemble = report["ensemble"]["baseline"]
        assert (ensemble["seeds"], ensemble["folds"]) == (1, 2)
        assert set(ensemble) >= {"auc", "accuracy"}

    def test_deltas_use_the_means(self) -> None:
        """Percentage deltas compare the mean of each paradigm."""
        baseline = _paradigm({"a": {"auc": 0.5}}, {"a": {"auc": 0.5}})
        ctl = _paradigm({"a": {"auc": 0.6}}, {"a": {"auc": 0.6}})

        report = _report(baseline=baseline, ctl=ctl)

        deltas = report["comparisons"]["test"]["auc"]["delta_pct_of_means"]
        assert deltas["ctl_vs_baseline"] == pytest.approx(20.0)

    def test_missing_optional_paradigms_are_omitted(self) -> None:
        """Only paradigms that were evaluated appear, and only their deltas."""
        report = _report(baseline=_paradigm({"a": {}}), ctl=_paradigm({"a": {}}))

        for cohort in ("test", "validation"):
            auc = report["comparisons"][cohort]["auc"]
            assert set(auc["paradigms"]) == {"baseline", "ctl"}
            assert set(auc["delta_pct_of_means"]) == {"ctl_vs_baseline"}


class TestValidationStatistics:
    """Validates that the report also carries each paradigm's validation sweep."""

    def test_validation_mean_and_std_come_from_the_validation_statistics(
        self,
    ) -> None:
        """The validation entries are not copies of the test entries."""
        val = {"a": {"auc": 0.2}, "b": {"auc": 0.4}}
        test = {"a": {"auc": 0.6}, "b": {"auc": 0.8}}

        report = _report(baseline=_paradigm(val, test))

        on_val = report["comparisons"]["validation"]["auc"]["paradigms"]["baseline"]
        on_test = report["comparisons"]["test"]["auc"]["paradigms"]["baseline"]
        assert on_val["mean"] == pytest.approx(0.3)
        assert on_val["std"] == pytest.approx(0.1)
        assert on_test["mean"] == pytest.approx(0.7)

    def test_validation_statistics_do_not_change_the_test_entries(self) -> None:
        """Test entries stay the same when only the validation metrics move, as
        long as the run selected on validation is the same."""
        test = {"a": {"auc": 0.6}, "b": {"auc": 0.8}}
        first = _report(
            baseline=_paradigm({"a": {"auc": 0.2}, "b": {"auc": 0.9}}, test)
        )
        second = _report(
            baseline=_paradigm({"a": {"auc": 0.1}, "b": {"auc": 0.5}}, test)
        )

        assert first["comparisons"]["test"] == second["comparisons"]["test"]
        assert first["comparisons"]["validation"] != second["comparisons"]["validation"]

    def test_validation_entries_have_no_selected_run_value(self) -> None:
        """The selected run is shown on test only; on validation it would be the
        value it was chosen for."""
        report = _report(baseline=_paradigm({"a": {}}))

        shown = report["comparisons"]["validation"]["auc"]["paradigms"]["baseline"]
        assert set(shown) == {"mean", "std", "seed_std", "fold_std"}

    def test_validation_deltas_use_the_validation_means(self) -> None:
        """Percentage deltas of the validation entries compare validation means."""
        baseline = _paradigm({"a": {"auc": 0.5}}, {"a": {"auc": 0.9}})
        ctl = _paradigm({"a": {"auc": 0.6}}, {"a": {"auc": 0.9}})

        report = _report(baseline=baseline, ctl=ctl)

        deltas = report["comparisons"]["validation"]["auc"]["delta_pct_of_means"]
        assert deltas["ctl_vs_baseline"] == pytest.approx(20.0)
        test_deltas = report["comparisons"]["test"]["auc"]["delta_pct_of_means"]
        assert test_deltas["ctl_vs_baseline"] == pytest.approx(0.0)


class TestInputValidation:
    """Validates the refusal of inconsistent inputs."""

    def test_test_payload_marked_as_validation_raises(self) -> None:
        """A file computed on the wrong cohort is refused."""
        val, _ = _paradigm({"a": {}})
        with pytest.raises(ValueError, match="cohort"):
            build_comparative_report(
                test_results={"baseline": val}, val_results={"baseline": val}
            )

    def test_different_paradigms_in_val_and_test_raise(self) -> None:
        """Validation and test results must cover the same paradigms."""
        val, test = _paradigm({"a": {}})
        with pytest.raises(ValueError, match="paradigms"):
            build_comparative_report(
                test_results={"baseline": test}, val_results={"ctl": val}
            )

    def test_paradigms_trained_on_different_splits_are_refused(self) -> None:
        """Results from different splits are not comparable, so they cannot share
        a report. The error names both split IDs."""
        with pytest.raises(ValueError, match="split_a.*split_b|split_b.*split_a"):
            _report(
                baseline=_paradigm({"a": {}}, split_id="split_a"),
                ctl=_paradigm({"a": {}}, split_id="split_b"),
            )

    def test_validation_and_test_of_different_configurations_are_refused(self) -> None:
        """A paradigm's validation and test files must describe one configuration,
        or the run selected on validation would be looked up in another."""
        val = _payload("val", {"a": {}}, config="config_a")
        test = _payload("test", {"a": {}}, config="config_b")
        with pytest.raises(ValueError, match="configuration"):
            build_comparative_report(
                test_results={"baseline": test}, val_results={"baseline": val}
            )

    def test_selected_seed_missing_from_test_results_raises(self) -> None:
        """A seed chosen on validation must have runs in the test results."""
        val = _payload("val", {"a": {"auc": 0.9}})
        test = _payload("test", {"other": {"seed": 5}})
        with pytest.raises(ValueError, match="Seed 0"):
            build_comparative_report(
                test_results={"baseline": test}, val_results={"baseline": val}
            )


class TestResolveConfiguration:
    """Validates choosing the configuration a paradigm contributes to a report."""

    def _results(self, layout: ResultsLayout, paradigm: str, config: str, *cohorts):
        """Creates (empty) results files for a configuration and cohorts."""
        for cohort in cohorts:
            path = Path(layout.metrics_path(paradigm, config, cohort))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")

    def test_the_only_evaluated_configuration_is_used(self, tmp_path: Path) -> None:
        """With one configuration that has both cohorts, no choice is needed."""
        layout = ResultsLayout(str(tmp_path))
        self._results(layout, "ctl", "aaa", "val", "test")

        assert resolve_configuration(layout, "ctl") == "aaa"

    def test_configurations_without_both_cohorts_do_not_count(
        self, tmp_path: Path
    ) -> None:
        """A configuration evaluated on one cohort only cannot be reported."""
        layout = ResultsLayout(str(tmp_path))
        self._results(layout, "ctl", "aaa", "test")

        assert resolve_configuration(layout, "ctl") is None

    def test_no_results_gives_none(self, tmp_path: Path) -> None:
        """A paradigm without results contributes nothing."""
        assert resolve_configuration(ResultsLayout(str(tmp_path)), "qiskit_qtl") is None

    def test_several_configurations_need_an_explicit_choice(
        self, tmp_path: Path
    ) -> None:
        """Choosing between configurations silently would be a hidden decision."""
        layout = ResultsLayout(str(tmp_path))
        self._results(layout, "qiskit_qtl", "aaa", "val", "test")
        self._results(layout, "qiskit_qtl", "bbb", "val", "test")

        with pytest.raises(ValueError, match="configuration"):
            resolve_configuration(layout, "qiskit_qtl")
        assert resolve_configuration(layout, "qiskit_qtl", "bbb") == "bbb"

    def test_an_unavailable_choice_raises(self, tmp_path: Path) -> None:
        """A requested configuration must have both cohorts evaluated."""
        layout = ResultsLayout(str(tmp_path))
        self._results(layout, "qiskit_qtl", "aaa", "val", "test")

        with pytest.raises(ValueError, match="zzz"):
            resolve_configuration(layout, "qiskit_qtl", "zzz")

    def test_a_filter_picks_the_configuration_and_spares_the_references(
        self, tmp_path: Path
    ) -> None:
        """`--where quantum_lr=none` leaves one Qiskit configuration of two,
        and CTL, which cannot set the rate, keeps its own."""
        layout = ResultsLayout(str(tmp_path))
        reference = build_spec("qiskit_qtl")
        searched = build_spec("qiskit_qtl", quantum_lr=0.01)
        ctl = build_spec("ctl")
        for spec in (reference, searched, ctl):
            for cohort in ("val", "test"):
                path = Path(layout.metrics_path(spec.paradigm, config_id(spec), cohort))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"configuration": config_payload(spec)}))
        selection = ConfigurationFilter(where=parse_where(["quantum_lr=none"]))

        assert resolve_configuration(layout, "qiskit_qtl", None, selection) == (
            config_id(reference)
        )
        assert resolve_configuration(layout, "ctl", None, selection) == config_id(ctl)


def test_percentage_delta_is_zero_for_a_zero_base() -> None:
    """A zero baseline gives 0.0 instead of dividing by zero."""
    assert calculate_percentage_delta(0.0, 0.5) == 0.0
    assert calculate_percentage_delta(0.5, 0.6) == pytest.approx(20.0)
