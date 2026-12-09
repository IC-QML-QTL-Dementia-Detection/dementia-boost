"""Selection of configurations for analysis: by paradigm, study, and spec field.

A study or a filter picks many configurations at once, so a table or a figure
does not need a long list of hash IDs.

- `parse_where` reads `--where field=value[,value...]` arguments. Values are
  normalised as the spec stores them (`normalize_field`), so `ansatz=paper`
  matches a spec that stores the base paper's Ansatz as `None`, and
  `quantum_lr=1e-2` matches `0.01`; `none` matches an unset field.
- `read_study_manifest` and `study_configurations` read the configurations a
  parameter study lists in its manifest.
- `ConfigurationFilter` combines a paradigm, a study, and field conditions and
  says whether a configuration passes.

A condition on a field a paradigm cannot set (for example `ansatz` for the
baseline and CTL) leaves that paradigm's configurations unfiltered, so the
reference paradigms stay in a comparison; restrict the paradigm to leave them
out.
"""

import dataclasses
import json
import os
import types
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Union, get_args, get_origin

from dementia_boost.core.identity import (
    RUN_ONLY_FIELDS,
    Paradigm,
    RunSpec,
    normalize_field,
    uses_field,
)
from dementia_boost.core.layout import ResultsLayout

FILTER_FIELDS: frozenset[str] = frozenset(
    field.name for field in dataclasses.fields(RunSpec)
) - frozenset(RUN_ONLY_FIELDS)
"""Fields a filter can test: every field that defines a configuration."""

NONE_VALUE = "none"
"""The value that matches an unset field."""


def _value_type(annotation: Any) -> type:
    """Returns the type of a field's values, without its `None` alternative.

    Args:
        annotation: The field's annotation, for example `int | None`.

    Returns:
        The type, for example `int`.
    """
    if get_origin(annotation) in (Union, types.UnionType):
        return next(kind for kind in get_args(annotation) if kind is not type(None))
    return annotation


_FIELD_TYPES: dict[str, type] = {
    field.name: _value_type(field.type) for field in dataclasses.fields(RunSpec)
}


def _parse_value(name: str, text: str) -> Any:
    """Reads one value of a field from its text and normalises it.

    Args:
        name: The field name.
        text: The value as typed.

    Returns:
        The value in the form the spec stores.

    Raises:
        ValueError: If the text is not a value of the field's type.
    """
    if text.lower() == NONE_VALUE:
        return None
    kind = _FIELD_TYPES[name]
    if kind is bool:
        if text.lower() not in ("true", "false"):
            raise ValueError(f"{name} is true or false, got {text!r}.")
        return normalize_field(name, text.lower() == "true")
    try:
        return normalize_field(name, kind(text))
    except ValueError as error:
        raise ValueError(f"{text!r} is not a value of {name}: {error}") from error


def parse_where(items: Sequence[str]) -> dict[str, frozenset[Any]]:
    """Parses `field=value[,value...]` conditions.

    Values of one field are alternatives (any of them passes); conditions on
    different fields must all hold.

    Args:
        items: The conditions, for example `["ansatz=paper,trainable_zz",
            "reupload=true"]`.

    Returns:
        Mapping of field name to the normalised values it accepts.

    Raises:
        ValueError: If an item is not `field=value`, names a field that does
            not define a configuration, names a field twice, or has a value
            that is not of the field's type.
    """
    conditions: dict[str, frozenset[Any]] = {}
    for item in items:
        name, separator, text = item.partition("=")
        name = name.strip()
        if not separator or not name or not text.strip():
            raise ValueError(f"Expected field=value[,value...], got {item!r}.")
        if name not in FILTER_FIELDS:
            raise ValueError(
                f"Cannot filter on {name!r}; the fields are {sorted(FILTER_FIELDS)}."
            )
        if name in conditions:
            raise ValueError(
                f"{name} is given twice; list its values with commas instead."
            )
        conditions[name] = frozenset(
            _parse_value(name, value.strip()) for value in text.split(",")
        )
    return conditions


def read_study_manifest(name: str, layout: ResultsLayout) -> dict[str, Any]:
    """Reads the manifest of a study.

    Args:
        name: The study name.
        layout: Where the manifest was written.

    Returns:
        The manifest, as `training.grid.study_manifest` builds it.

    Raises:
        FileNotFoundError: If the study has no manifest; the message lists the
            studies that have one.
    """
    path = layout.study_manifest_path(name)
    if not os.path.exists(path):
        directory = os.path.dirname(path)
        known = (
            sorted(
                os.path.splitext(entry)[0]
                for entry in os.listdir(directory)
                if entry.endswith(".json")
            )
            if os.path.isdir(directory)
            else []
        )
        raise FileNotFoundError(f"Study {name!r} has no manifest; studies: {known}.")
    with open(path) as handle:
        return json.load(handle)


def study_configurations(name: str, layout: ResultsLayout) -> list[str]:
    """Lists the configurations of a study, in the order of its cells.

    Args:
        name: The study name.
        layout: Where the manifest was written.

    Returns:
        The `config_id` of each cell.

    Raises:
        FileNotFoundError: If the study has no manifest.
    """
    return [cell["config_id"] for cell in read_study_manifest(name, layout)["cells"]]


@dataclasses.dataclass(frozen=True)
class ConfigurationFilter:
    """Which configurations an analysis takes.

    Attributes:
        paradigms: The paradigms to keep, or None for every paradigm.
        configurations: The `config_id`s to keep (a study's cells), or None
            for every configuration.
        where: Field conditions from `parse_where`.
    """

    paradigms: frozenset[Paradigm] | None = None
    configurations: frozenset[str] | None = None
    where: Mapping[str, frozenset[Any]] = dataclasses.field(default_factory=dict)

    def accepts(self, configuration: str, spec: Mapping[str, Any]) -> bool:
        """Says whether a configuration passes the filter.

        Args:
            configuration: Its `config_id`.
            spec: Its serialised spec (`RunSpec.to_dict`, or a results file's
                `configuration.spec`, which leaves unset fields out).

        Returns:
            True if the paradigm and the study keep it and every condition on
            a field its paradigm can set holds.
        """
        paradigm = Paradigm(spec["paradigm"])
        if self.paradigms is not None and paradigm not in self.paradigms:
            return False
        if self.configurations is not None and configuration not in self.configurations:
            return False
        return all(
            normalize_field(name, spec.get(name)) in values
            for name, values in self.where.items()
            if uses_field(paradigm, name)
        )


def build_filter(
    layout: ResultsLayout,
    paradigms: Collection[Paradigm | str] | None = None,
    study: str | None = None,
    where: Sequence[str] = (),
) -> ConfigurationFilter:
    """Builds a filter from command-line style arguments.

    Args:
        layout: Where the study manifest is read from.
        paradigms: The paradigms to keep, or None for every paradigm.
        study: A study name, to keep only its configurations.
        where: `field=value[,value...]` conditions (see `parse_where`).

    Returns:
        The filter.

    Raises:
        FileNotFoundError: If the study has no manifest.
        ValueError: If a condition cannot be parsed.
    """
    return ConfigurationFilter(
        paradigms=(
            frozenset(Paradigm(paradigm) for paradigm in paradigms)
            if paradigms
            else None
        ),
        configurations=(
            frozenset(study_configurations(study, layout))
            if study is not None
            else None
        ),
        where=parse_where(where),
    )
