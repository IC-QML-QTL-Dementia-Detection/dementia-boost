"""Tests for the results table of many configurations.

Regression coverage
-------------------
- An interval computed over every (fold, seed) run would count the five runs
  of one seed as five replicates and mix the fold differences, which every
  configuration shares, into the seed noise.
- A table sorted on test would choose configurations on the test cohort.
"""

import math

import pytest
from conftest import build_spec

from dementia_boost.core.identity import Paradigm, RunSpec, config_id
from dementia_boost.core.layout import config_payload
from dementia_boost.models.weight_counts import weight_counts
from dementia_boost.telemetry.results_table import rank_rows, results_rows

_LABELS = [0, 1, 0, 1]
_METRICS = ("accuracy", "precision", "recall", "f1_score", "auc")


def _payload(spec: RunSpec, cohort: str, auc: dict[tuple[int, int], float]) -> dict:
    """A results payload whose runs have the given AUC per (fold, seed)."""
    runs = []
    for (fold, seed), value in auc.items():
        runs.append(
            {
                "run_id": f"{fold}-{seed}",
                "seed": seed,
                "fold": fold,
                **dict.fromkeys(_METRICS, value),
                "y_true": _LABELS,
                "y_prob": [0.2, 0.8, 0.3, 0.7],
                "confusion_matrix": [[2, 0], [0, 2]],
            }
        )
    return {
        "cohort": cohort,
        "configuration": config_payload(spec),
        "individual_runs": runs,
    }


def test_the_interval_is_over_seeds_averaged_over_their_folds() -> None:
    """Fold offsets cancel in the seed means; the t interval uses 3 seeds."""
    spec = build_spec(Paradigm.QISKIT_QTL)
    seeds = {0: 0.6, 1: 0.7, 2: 0.8}
    auc = {(0, s): v + 0.2 for s, v in seeds.items()} | {
        (1, s): v - 0.2 for s, v in seeds.items()
    }

    (row,) = results_rows({config_id(spec): _payload(spec, "val", auc)})

    half_width = 4.302653 * 0.1 / math.sqrt(3)
    assert row["seeds"] == 3 and row["runs"] == 6
    assert row["val_auc_mean"] == pytest.approx(0.7)
    assert row["val_auc_low"] == pytest.approx(0.7 - half_width, abs=1e-6)
    assert row["val_auc_high"] == pytest.approx(0.7 + half_width, abs=1e-6)
    assert row["val_auc_fold_std"] == pytest.approx(0.2)


def test_rows_are_ranked_on_validation_even_with_test_columns() -> None:
    """The better configuration on validation comes first, whatever test says."""
    better = build_spec(Paradigm.QISKIT_QTL, n_qubits=4)
    worse = build_spec(Paradigm.QISKIT_QTL, n_qubits=6)
    val = {
        config_id(better): _payload(better, "val", {(0, 0): 0.8, (0, 1): 0.8}),
        config_id(worse): _payload(worse, "val", {(0, 0): 0.6, (0, 1): 0.6}),
    }
    test = {
        config_id(better): _payload(better, "test", {(0, 0): 0.5, (0, 1): 0.5}),
        config_id(worse): _payload(worse, "test", {(0, 0): 0.9, (0, 1): 0.9}),
    }

    rows = rank_rows(results_rows(val, test), "auc")

    assert [row["config_id"] for row in rows] == [config_id(better), config_id(worse)]
    assert [row["label"] for row in rows] == ["4q", "6q"]


def test_equal_circuit_weights_for_the_matched_ansatze() -> None:
    """The paper Ansatz at 6 x 4 and the linear HEA at 6 x 6 train 72 weights,
    the pairing the equal-parameter comparison relies on."""
    paper = weight_counts(
        build_spec(Paradigm.QISKIT_QTL, n_qubits=6, n_layers=4).to_dict()
    )
    matched = weight_counts(
        build_spec(
            Paradigm.QISKIT_QTL,
            n_qubits=6,
            n_layers=6,
            ansatz="hardware_efficient_linear",
        ).to_dict()
    )

    assert paper == {"circuit_weights": 72, "trainable_weights": 2305 * 6 + 72 + 7}
    assert matched["circuit_weights"] == 72
