"""Tests for which study figures are drawn and from which data.

The visualizer is replaced by one that records its calls, so nothing renders.

Regression coverage
-------------------
- A heatmap with qubits and layers swapped would put every cell in the wrong
  place, and one that merged the embeddings would mix two grids in one.
- Study figures drawn from test would choose configurations on the test
  cohort.
"""

from typing import Any

import pytest
from conftest import build_spec

from dementia_boost.core.identity import Paradigm, RunSpec, config_id
from dementia_boost.core.layout import config_payload
from dementia_boost.viz.study_plots import plot_study

_METRICS = ("accuracy", "precision", "recall", "f1_score", "auc")


class _Recorder:
    """Stands in for `StudyVisualizer`, recording every figure asked for."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str):
        def record(*arguments: Any) -> None:
            self.calls.append((name, arguments))

        return record

    def called(self, name: str) -> list[tuple[Any, ...]]:
        return [arguments for called, arguments in self.calls if called == name]


def _payload(spec: RunSpec, cohort: str, auc: float) -> dict:
    """A results payload of two seeds on one fold, both at the given AUC."""
    return {
        "cohort": cohort,
        "configuration": config_payload(spec),
        "individual_runs": [
            {
                "run_id": str(seed),
                "seed": seed,
                "fold": 0,
                **dict.fromkeys(_METRICS, auc),
                "y_true": [0, 1, 0, 1],
                "y_prob": [0.2, 0.8, 0.3, 0.7],
                "confusion_matrix": [[2, 0], [0, 2]],
            }
            for seed in (0, 1)
        ],
    }


def _study(cohort: str, offset: float = 0.0) -> dict[str, dict]:
    """Qubits 2 or 3 by layers 1, 2 or 3, for two embeddings."""
    results = {}
    for embedding in ("angle", "rx"):
        for qubits in (2, 3):
            for layers in (1, 2, 3):
                spec = build_spec(
                    Paradigm.QISKIT_QTL,
                    embedding=embedding,
                    n_qubits=qubits,
                    n_layers=layers,
                )
                auc = qubits / 10 + layers / 100 + offset
                results[config_id(spec)] = _payload(spec, cohort, auc)
    return results


def test_heatmaps_put_qubits_on_rows_and_split_by_the_other_fields() -> None:
    """One panel per embedding; each cell sits at its (qubits, layers)."""
    recorder = _Recorder()

    plot_study(_study("val"), recorder)  # type: ignore[arg-type]

    ((panels, metric, cohort, filename),) = recorder.called("plot_heatmaps")
    assert (metric, cohort, filename) == ("auc", "validation", "heatmap_auc.png")
    assert [panel.title for panel in panels] == ["angle", "rx"]
    for panel in panels:
        assert panel.qubits == (2, 3) and panel.layers == (1, 2, 3)
        assert panel.cells[(3, 1)].mean == pytest.approx(0.31)
        assert panel.cells[(2, 3)].mean == pytest.approx(0.23)


def test_validation_is_drawn_unless_test_results_are_given() -> None:
    """Without test results only validation is drawn; with them, `_test` too."""
    val, test = _study("val"), _study("test", offset=0.5)
    alone, both = _Recorder(), _Recorder()

    plot_study(val, alone)  # type: ignore[arg-type]
    plot_study(val, both, test_results=test)  # type: ignore[arg-type]

    assert all(
        cohort == "validation" for *_, cohort, _ in alone.called("plot_heatmaps")
    )
    ((validation, *_), (tested, _, cohort, filename)) = both.called("plot_heatmaps")
    assert validation[0].cells[(2, 1)].mean == pytest.approx(0.21)
    assert (cohort, filename) == ("test", "heatmap_auc_test.png")
    assert tested[0].cells[(2, 1)].mean == pytest.approx(0.71)
