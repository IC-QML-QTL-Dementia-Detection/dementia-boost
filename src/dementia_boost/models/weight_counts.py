"""Number of weights a configuration trains, counted on the model it builds.

Comparisons "at equal parameters" between Ansätze count the trainable circuit
weights; the pre-net, whose size depends only on the qubit count, dwarfs them
(13,830 against 72 at 6 qubits and 4 layers), so the total is given next to
them. The counts come from the modules themselves, never from a formula kept
apart from the model code.
"""

from collections.abc import Mapping
from typing import Any

from qiskit.primitives import StatevectorEstimator
from torch import nn

from dementia_boost.core.identity import (
    DEFAULT_BLOCK,
    DEFAULT_CLASSICAL_HEAD,
    Paradigm,
)
from dementia_boost.models.classical_cnn import (
    ClassicalClassifierHead,
    DementiaClassifier,
    LeNetFeatureExtractor,
    build_classical_head,
)
from dementia_boost.models.quantum_cnn import QiskitQuantumClassifierHead


def _trainable(module: nn.Module) -> int:
    """Counts the trainable weights of a module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def weight_counts(spec: Mapping[str, Any]) -> dict[str, int | None]:
    """Counts the weights a configuration trains.

    The baseline trains the whole network; a transfer head trains only the
    head, since the backbone is frozen.

    Args:
        spec: A serialised spec (`RunSpec.to_dict`, or a results file's
            `configuration.spec`).

    Returns:
        `circuit_weights` (the variational circuit's weights; None for a
        classical model) and `trainable_weights` (every weight the
        configuration trains).
    """
    paradigm = Paradigm(spec["paradigm"])
    if paradigm is Paradigm.BASELINE:
        model = DementiaClassifier(
            feature_extractor=LeNetFeatureExtractor(),
            classifier_head=ClassicalClassifierHead(use_sigmoid=False),
        )
        return {"circuit_weights": None, "trainable_weights": _trainable(model)}
    if paradigm is Paradigm.CTL:
        head = build_classical_head(
            spec.get("head") or DEFAULT_CLASSICAL_HEAD,
            hidden_features=spec.get("hidden_features"),
        )
        return {"circuit_weights": None, "trainable_weights": _trainable(head)}
    quantum = QiskitQuantumClassifierHead(
        n_qubits=spec["n_qubits"],
        n_layers=spec["n_layers"],
        embedding=spec["embedding"],
        block=spec.get("ansatz") or DEFAULT_BLOCK,
        reupload=bool(spec.get("reupload")),
        estimator=StatevectorEstimator(),
    )
    return {
        "circuit_weights": _trainable(quantum.qnn),
        "trainable_weights": _trainable(quantum),
    }
