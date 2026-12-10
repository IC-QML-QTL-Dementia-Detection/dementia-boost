"""Run identity: the typed run specification, its hash IDs, and its label.

A run is described by a `RunSpec`. Two IDs are derived from it by hashing:

- `config_id` hashes every field except the seed, so the seeds of one
  configuration share it.
- `run_id` hashes every field, seed included.

IDs are opaque: nothing recovers configuration from a name. The spec itself is
stored next to the results, and the label is a readable rendering of it for
plots and logs. Fields that are `None` are left out of the hash, so adding a new
optional field later does not change any existing ID.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from typing import Any

ID_LENGTH = 12


class Paradigm(StrEnum):
    """The training paradigms, as the single definition of their names."""

    BASELINE = "baseline"
    CTL = "ctl"
    QISKIT_QTL = "qiskit_qtl"


DEFAULT_BLOCK = "paper"
DEFAULT_CLASSICAL_HEAD = "paper"

_CLASSICAL_HEAD_FIELDS = ("head", "hidden_features")
_HEAD_FIELDS = (
    *_CLASSICAL_HEAD_FIELDS,
    "embedding",
    "ansatz",
    "reupload",
    "n_qubits",
    "n_layers",
    "quantum_lr",
    "gradient",
    "spsa_epsilon",
    "backbone_id",
)
RUN_ONLY_FIELDS = ("seed", "fold", "backbone_id")
"""Fields that tell the runs of one configuration apart and are left out of
its `config_id`: the seed, the cross-validation fold, and the backbone, which
is selected per fold."""

_REQUIRED: dict[Paradigm, tuple[str, ...]] = {
    Paradigm.BASELINE: ("fold",),
    Paradigm.CTL: ("fold", "backbone_id"),
    Paradigm.QISKIT_QTL: (
        "fold",
        "embedding",
        "n_qubits",
        "n_layers",
        "gradient",
        "spsa_epsilon",
        "backbone_id",
    ),
}
_FORBIDDEN: dict[Paradigm, tuple[str, ...]] = {
    Paradigm.BASELINE: _HEAD_FIELDS,
    Paradigm.CTL: (
        "embedding",
        "ansatz",
        "reupload",
        "n_qubits",
        "n_layers",
        "quantum_lr",
        "gradient",
        "spsa_epsilon",
    ),
    Paradigm.QISKIT_QTL: _CLASSICAL_HEAD_FIELDS,
}
_FLOAT_FIELDS = ("lr", "lr_gamma", "quantum_lr", "spsa_epsilon")


def normalize_field(name: str, value: Any) -> Any:
    """Gives a spec field's value the form the spec stores.

    The paradigm becomes a `Paradigm`, the base paper's Ansatz and classical
    head and "no re-uploading" become `None`, and the float fields become
    floats, so one configuration has one form. `RunSpec` stores every field in
    this form, and code that compares a value with a stored spec (a filter, for
    example) normalises it the same way.

    Args:
        name: The field name.
        value: The value as given.

    Returns:
        The stored form of the value.
    """
    if value is None:
        return None
    if name == "paradigm":
        return Paradigm(value)
    if (
        (name == "ansatz" and value == DEFAULT_BLOCK)
        or (name == "head" and value == DEFAULT_CLASSICAL_HEAD)
        or (name == "reupload" and value is False)
    ):
        return None
    if name in _FLOAT_FIELDS:
        return float(value)
    return value


def uses_field(paradigm: Paradigm | str, name: str) -> bool:
    """Says whether a paradigm's specs can set a field.

    Args:
        paradigm: The paradigm.
        name: The field name.

    Returns:
        False for a field the paradigm forbids (for example `ansatz` for a
        classical head), True otherwise.
    """
    return name not in _FORBIDDEN[Paradigm(paradigm)]


def short_hash(payload: Mapping[str, Any]) -> str:
    """Hashes a mapping into a short, stable identifier.

    The mapping is serialised as JSON with sorted keys and compact separators
    after dropping `None` values, then hashed with SHA-256.

    Args:
        payload: JSON-serialisable mapping.

    Returns:
        The first `ID_LENGTH` lowercase hex characters of the digest.
    """
    kept = {key: value for key, value in payload.items() if value is not None}
    text = json.dumps(kept, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:ID_LENGTH]


@dataclass(frozen=True)
class RunSpec:
    """Everything that defines a training run.

    Fields that do not apply to a paradigm must be `None`, and fields it needs
    must be set; this is checked on construction.

    Attributes:
        paradigm: The training paradigm.
        lr: Learning rate of the classical parameters.
        lr_step_size: Epochs between `StepLR` decays.
        lr_gamma: `StepLR` decay factor.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        split_id: ID of the cross-validation scheme (test cohort and folds) the
            run was trained on.
        seed: Random seed of the run.
        fold: The cross-validation fold the run trained and validated on
            (required; optional in the type only because it follows the
            fields without defaults). Heads take the fold of their backbone.
        embedding: Registry name of the embedding (feature map) that loads the
            features into the circuit (quantum heads only).
        ansatz: Registry name of the Ansatz, the variational block repeated
            after the embedding, or `None` for the base paper's block (quantum
            heads only). `DEFAULT_BLOCK` is stored as `None`, so one circuit
            has one ID.
        reupload: `True` to repeat the embedding before every layer, or
            `None` to apply it once (quantum heads only). `False` is stored as
            `None`.
        n_qubits: Number of qubits (quantum heads only).
        n_layers: Number of variational block layers (quantum heads only).
        quantum_lr: Learning rate of the circuit weights, or `None` to share `lr`
            (quantum heads only).
        gradient: Gradient method, for example "spsa_loss_level" (quantum heads
            only).
        spsa_epsilon: SPSA perturbation size (quantum heads only).
        backbone_id: `run_id` of the baseline the head was built on (heads only).
        head: Registry name of the classical head, or `None` for the base
            paper's head (classical transfer heads only).
            `DEFAULT_CLASSICAL_HEAD` is stored as `None`, so one head has one
            ID.
        hidden_features: Width of the classical head's hidden layer, or `None`
            for the head's own default width (classical transfer heads only).
    """

    paradigm: Paradigm
    lr: float
    lr_step_size: int
    lr_gamma: float
    epochs: int
    batch_size: int
    split_id: str
    seed: int
    fold: int | None = None
    embedding: str | None = None
    ansatz: str | None = None
    reupload: bool | None = None
    n_qubits: int | None = None
    n_layers: int | None = None
    quantum_lr: float | None = None
    gradient: str | None = None
    spsa_epsilon: float | None = None
    backbone_id: str | None = None
    head: str | None = None
    hidden_features: int | None = None

    def __post_init__(self) -> None:
        """Normalises the paradigm, the defaults, and the float fields, then
        validates the spec.

        The base paper's Ansatz and "no re-uploading" are stored as `None`, and
        so is the base paper's classical head, so naming a default explicitly
        gives the same ID as leaving it out.

        Raises:
            ValueError: If a field the paradigm needs is `None`, or a field it
                does not use is set.
        """
        for spec_field in fields(self):
            name = spec_field.name
            object.__setattr__(self, name, normalize_field(name, getattr(self, name)))

        paradigm = self.paradigm.value
        for name in _REQUIRED[self.paradigm]:
            if getattr(self, name) is None:
                raise ValueError(f"A {paradigm} spec requires {name}.")
        for name in _FORBIDDEN[self.paradigm]:
            if getattr(self, name) is not None:
                raise ValueError(f"A {paradigm} spec must not set {name}.")
        if self.fold is not None and self.fold < 0:
            raise ValueError(f"The fold must not be negative, got {self.fold}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialises the spec, every field included (`None` ones too).

        Returns:
            A JSON-serialisable dictionary, with the paradigm as its name.
        """
        data = asdict(self)
        data["paradigm"] = self.paradigm.value
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunSpec":
        """Rebuilds a spec from `to_dict` output, in any key order.

        Args:
            data: Mapping with the spec's fields.

        Returns:
            The validated spec.
        """
        return cls(**data)


def configuration_fields(spec: RunSpec) -> dict[str, Any]:
    """Serialises the fields that define a configuration.

    Every field except `RUN_ONLY_FIELDS` (seed, fold, backbone), so the runs of
    one configuration on every fold and seed share them.

    Args:
        spec: The run specification.

    Returns:
        The serialised spec without the run-only fields.
    """
    payload = spec.to_dict()
    for name in RUN_ONLY_FIELDS:
        del payload[name]
    return payload


def config_id(spec: RunSpec) -> str:
    """Hashes every field of the spec except the seed, the fold, and the backbone.

    The configuration is what a study ranks: the same hyperparameters on every
    fold, each fold with its own backbone, averaged over the seeds.

    Args:
        spec: The run specification.

    Returns:
        The ID shared by all runs of one configuration, across folds and seeds.
    """
    return short_hash(configuration_fields(spec))


def run_id(spec: RunSpec) -> str:
    """Hashes every field of the spec, the seed, fold, and backbone included.

    Args:
        spec: The run specification.

    Returns:
        The ID of this one run.
    """
    return short_hash(spec.to_dict())


def backbone_id_of(baseline: RunSpec) -> str:
    """Returns the ID that heads built on a baseline record as their backbone.

    Args:
        baseline: The spec of a baseline run.

    Returns:
        The baseline's `run_id`.

    Raises:
        ValueError: If the spec is not a baseline.
    """
    if baseline.paradigm is not Paradigm.BASELINE:
        raise ValueError(
            f"Only a baseline spec can be a backbone, got {baseline.paradigm.value}."
        )
    return run_id(baseline)


def label(spec: RunSpec, include_seed: bool = True) -> str:
    """Renders the spec as a short readable string for plots and logs.

    The label is output only; nothing parses it.

    Args:
        spec: The run specification.
        include_seed: Whether to end the label with the fold and the seed,
            which name one run. Leave them out for legends that cover a whole
            configuration.

    Returns:
        For example `qiskit_qtl | angle | 6q x 4L | lr 0.0001 | fold 2 | seed 3`.
    """
    parts = [field_token("paradigm", spec.paradigm)]
    for name in ("head", "hidden_features", "embedding", "ansatz", "reupload"):
        if getattr(spec, name) is not None:
            parts.append(field_token(name, getattr(spec, name)))
    if spec.n_qubits is not None:
        parts.append(
            f"{field_token('n_qubits', spec.n_qubits)} x "
            f"{field_token('n_layers', spec.n_layers)}"
        )
    parts.append(field_token("lr", spec.lr))
    if spec.quantum_lr is not None:
        parts.append(field_token("quantum_lr", spec.quantum_lr))
    if include_seed:
        if spec.fold is not None:
            parts.append(field_token("fold", spec.fold))
        parts.append(field_token("seed", spec.seed))
    return " | ".join(parts)


_TOKEN_FORMATS: dict[str, str] = {
    "head": "head {}",
    "hidden_features": "width {}",
    "ansatz": "ansatz {}",
    "n_qubits": "{}q",
    "n_layers": "{}L",
    "fold": "fold {}",
    "seed": "seed {}",
}
_FLOAT_TOKEN_NAMES: dict[str, str] = {
    "lr": "lr",
    "lr_gamma": "gamma",
    "quantum_lr": "qlr",
    "spsa_epsilon": "spsa eps",
}
_UNSET_TOKENS: dict[str, str] = {
    "head": f"head {DEFAULT_CLASSICAL_HEAD}",
    "hidden_features": "default width",
    "ansatz": f"ansatz {DEFAULT_BLOCK}",
    "reupload": "no reupload",
    "quantum_lr": "qlr = lr",
}


def field_token(name: str, value: Any) -> str:
    """Renders one field of a spec for a label.

    `label` joins the tokens of the fields that are set; a label that names
    only the fields varying within a selection also renders the unset ones,
    which stand for a default (`ansatz paper`, `no reupload`).

    Args:
        name: The field name.
        value: The field's value, in the form the spec stores
            (`normalize_field`).

    Returns:
        For example `ansatz trainable_zz`, `6q`, `qlr 0.01`, or `reupload`.
    """
    if value is None:
        return _UNSET_TOKENS.get(name, f"{name} none")
    if name == "paradigm":
        return Paradigm(value).value
    if name == "reupload":
        return "reupload" if value else _UNSET_TOKENS[name]
    if name in _FLOAT_TOKEN_NAMES:
        return f"{_FLOAT_TOKEN_NAMES[name]} {value:g}"
    if name in _TOKEN_FORMATS:
        return _TOKEN_FORMATS[name].format(value)
    if name == "embedding":
        return str(value)
    return f"{name} {value}"
