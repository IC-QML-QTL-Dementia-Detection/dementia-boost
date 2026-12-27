"""Unit tests for the presentation names of the comparison plots.

Regression coverage
-------------------
- Configurations that differ in the Ansatz or in re-uploading got the same
  short name, so a presentation legend could not tell them apart.
"""

from dementia_boost.models.classical_cnn import CLASSICAL_HEADS
from dementia_boost.models.quantum_cnn import BLOCKS
from dementia_boost.viz.display_names import (
    ANSATZ_NAMES,
    CLASSICAL_HEAD_NAMES,
    production_label,
    production_labels,
)


def _spec(**fields) -> dict:
    """A serialised Qiskit QTL spec with the fields the names read."""
    return {
        "paradigm": "qiskit_qtl",
        "embedding": "angle",
        "ansatz": None,
        "reupload": None,
        **fields,
    }


class TestProductionLabel:
    """Validates the short name of one configuration."""

    def test_default_ansatz_names_only_paradigm_and_embedding(self) -> None:
        """The base paper's Ansatz without re-uploading adds nothing."""
        assert production_label(_spec()) == "QTL (Qiskit), Angle Embedding"

    def test_ansatz_and_reuploading_are_named_when_set(self) -> None:
        """A non-default Ansatz and re-uploading appear in the name."""
        assert production_label(_spec(ansatz="other", reupload=True)) == (
            "QTL (Qiskit), Angle Embedding, other, Re-uploading"
        )

    def test_every_registered_ansatz_has_a_presentation_name(self) -> None:
        """Every Ansatz in the registry has a short name, so no legend shows a
        raw registry name."""
        for ansatz in BLOCKS:
            assert ansatz in ANSATZ_NAMES
        assert production_label(_spec(ansatz="hardware_efficient_linear")) == (
            "QTL (Qiskit), Angle Embedding, HEA (Linear)"
        )

    def test_classical_heads_have_no_quantum_part(self) -> None:
        """Baseline and CTL specs carry no embedding."""
        assert production_label({"paradigm": "ctl", "embedding": None}) == "CTL"

    def test_classical_head_and_width_are_named_when_set(self) -> None:
        """The control head and an explicit width appear in the name, so the two
        CTL configurations are told apart in a legend."""
        for head in CLASSICAL_HEADS:
            assert head in CLASSICAL_HEAD_NAMES
        spec = {"paradigm": "ctl", "head": "tanh_bottleneck", "hidden_features": 8}
        assert production_label(spec) == "CTL, Tanh Bottleneck, Width 8"


def test_configurations_differing_in_reuploading_get_distinct_names() -> None:
    """Two configurations that differ only in re-uploading keep their names
    apart without falling back to the configuration ID."""
    names = production_labels({"a": _spec(), "b": _spec(reupload=True)})
    assert names["a"] != names["b"]
    assert "[" not in names["a"] + names["b"]


def test_names_the_short_name_hides_are_told_apart_by_the_varying_field() -> None:
    """Two circuit learning rates get the rate, not the configuration ID."""
    names = production_labels(
        {"a": _spec(quantum_lr=None), "b": _spec(quantum_lr=0.01)}
    )
    assert names == {
        "a": "QTL (Qiskit), Angle Embedding (qlr = lr)",
        "b": "QTL (Qiskit), Angle Embedding (qlr 0.01)",
    }
