"""Tests for selecting configurations by paradigm, study, and spec field.

Regression coverage
-------------------
- A filter that compared the typed text with the stored spec would never match
  `ansatz=paper` or `reupload=false`, because the spec stores those defaults
  as `None`, and would miss `quantum_lr=1e-2` against a stored `0.01` if it
  compared text.
"""

import json
from pathlib import Path

import pytest
from conftest import build_spec

from dementia_boost.core.identity import Paradigm, RunSpec, config_id
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.catalog import (
    ConfigurationFilter,
    build_filter,
    parse_where,
)


def _accepts(selection: ConfigurationFilter, spec: RunSpec) -> bool:
    """Applies a filter to a spec as the analysis scripts do."""
    return selection.accepts(config_id(spec), spec.to_dict())


def _where(*items: str) -> ConfigurationFilter:
    """Builds a filter from field conditions only."""
    return ConfigurationFilter(where=parse_where(items))


class TestWhere:
    """Field conditions match the stored form of the spec."""

    def test_default_values_match_the_specs_that_store_them_as_none(self) -> None:
        """`ansatz=paper` and `reupload=false` match the reference circuit."""
        reference = build_spec(Paradigm.QISKIT_QTL)
        other = build_spec(Paradigm.QISKIT_QTL, ansatz="trainable_zz", reupload=True)

        selection = _where("ansatz=paper", "reupload=false")

        assert _accepts(selection, reference)
        assert not _accepts(selection, other)

    def test_numbers_match_by_value_and_none_matches_an_unset_field(self) -> None:
        """`1e-2` matches `0.01`; `none` matches only a rate left unset."""
        explicit = build_spec(Paradigm.QISKIT_QTL, quantum_lr=0.01)
        unset = build_spec(Paradigm.QISKIT_QTL)

        assert _accepts(_where("quantum_lr=1e-2"), explicit)
        assert not _accepts(_where("quantum_lr=1e-2"), unset)
        assert _accepts(_where("quantum_lr=none"), unset)
        assert not _accepts(_where("quantum_lr=none"), explicit)

    def test_values_of_a_field_are_alternatives_and_fields_must_all_hold(
        self,
    ) -> None:
        """Commas give alternatives; a second condition narrows further."""
        four = build_spec(Paradigm.QISKIT_QTL, n_qubits=4)
        six = build_spec(Paradigm.QISKIT_QTL, n_qubits=6)
        six_reupload = build_spec(Paradigm.QISKIT_QTL, n_qubits=6, reupload=True)

        either = _where("n_qubits=4,6")
        assert _accepts(either, four) and _accepts(either, six)

        both = _where("n_qubits=4,6", "reupload=true")
        assert not _accepts(both, six)
        assert _accepts(both, six_reupload)

    def test_a_field_a_paradigm_cannot_set_leaves_it_unfiltered(self) -> None:
        """The baseline and CTL stay when the Ansatz is filtered."""
        selection = _where("ansatz=trainable_zz")

        assert _accepts(selection, build_spec(Paradigm.BASELINE))
        assert _accepts(selection, build_spec(Paradigm.CTL))
        assert not _accepts(selection, build_spec(Paradigm.QISKIT_QTL))

    def test_a_field_every_paradigm_has_filters_every_paradigm(self) -> None:
        """A learning rate condition applies to the references too."""
        selection = _where("lr=1e-2")

        assert not _accepts(selection, build_spec(Paradigm.BASELINE))
        assert not _accepts(selection, build_spec(Paradigm.CTL))

    @pytest.mark.parametrize(
        "items",
        [
            ["ansatz"],
            ["=paper"],
            ["ansatz="],
            ["colour=red"],
            ["seed=1"],
            ["fold=0"],
            ["n_qubits=six"],
            ["reupload=maybe"],
            ["paradigm=quantum"],
            ["n_qubits=4", "n_qubits=6"],
        ],
    )
    def test_malformed_conditions_are_refused(self, items: list[str]) -> None:
        """A typo never silently selects everything or nothing."""
        with pytest.raises(ValueError):
            parse_where(items)


class TestStudy:
    """A study keeps the configurations its manifest lists."""

    def test_only_the_cells_of_the_study_pass(self, tmp_path: Path) -> None:
        layout = ResultsLayout(str(tmp_path))
        inside = build_spec(Paradigm.QISKIT_QTL, n_qubits=4)
        outside = build_spec(Paradigm.QISKIT_QTL, n_qubits=6)
        path = Path(layout.study_manifest_path("demo"))
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({"cells": [{"config_id": config_id(inside), "varied": {}}]})
        )

        selection = build_filter(layout, study="demo")

        assert _accepts(selection, inside)
        assert not _accepts(selection, outside)

    def test_an_unknown_study_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="demo"):
            build_filter(ResultsLayout(str(tmp_path)), study="demo")
