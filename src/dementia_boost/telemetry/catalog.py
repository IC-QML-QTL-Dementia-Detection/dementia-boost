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
- `varying_fields` and `compact_labels` name the configurations of a selection
  by only the fields that differ among them, so a legend or a table row says
  what changes and nothing else.

A condition on a field a paradigm cannot set (for example `ansatz` for the
baseline and CTL) leaves that paradigm's configurations unfiltered, so the
reference paradigms stay in a comparison; restrict the paradigm to leave them
out.
"""

import argparse
import dataclasses
import json
import os
import types
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Union, get_args, get_origin

from dementia_boost.core.identity import (
    RUN_ONLY_FIELDS,
    Paradigm,
    RunSpec,
    field_token,
    normalize_field,
    uses_field,
)
from dementia_boost.core.layout import ResultsLayout

CONFIGURATION_FIELDS: tuple[str, ...] = tuple(
    field.name
    for field in dataclasses.fields(RunSpec)
    if field.name not in RUN_ONLY_FIELDS
)
"""The fields that define a configuration, in `RunSpec` order."""

FILTER_FIELDS: frozenset[str] = frozenset(CONFIGURATION_FIELDS)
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
        excluded: `config_id`s to leave out.
    """

    paradigms: frozenset[Paradigm] | None = None
    configurations: frozenset[str] | None = None
    where: Mapping[str, frozenset[Any]] = dataclasses.field(default_factory=dict)
    excluded: frozenset[str] = frozenset()

    def considers(self, paradigm: Paradigm | str, configuration: str) -> bool:
        """Says whether a configuration can pass, before its spec is read.

        Args:
            paradigm: Its paradigm.
            configuration: Its `config_id`.

        Returns:
            False if the paradigm, the study, or the exclusions rule it out.
        """
        return (
            (self.paradigms is None or Paradigm(paradigm) in self.paradigms)
            and (self.configurations is None or configuration in self.configurations)
            and configuration not in self.excluded
        )

    def accepts(self, configuration: str, spec: Mapping[str, Any]) -> bool:
        """Says whether a configuration passes the filter.

        Args:
            configuration: Its `config_id`.
            spec: Its serialised spec (`RunSpec.to_dict`, or a results file's
                `configuration.spec`, which leaves unset fields out).

        Returns:
            True if `considers` keeps it and every condition on a field its
            paradigm can set holds.
        """
        paradigm = Paradigm(spec["paradigm"])
        if not self.considers(paradigm, configuration):
            return False
        return all(
            normalize_field(name, spec.get(name)) in values
            for name, values in self.where.items()
            if uses_field(paradigm, name)
        )


def varying_fields(specs: Collection[Mapping[str, Any]]) -> list[str]:
    """Lists the fields whose value differs within a selection.

    A field is compared only among the configurations whose paradigm can set
    it, so the baseline's missing embedding does not make the embedding vary
    when every quantum configuration has the same one.

    Args:
        specs: Serialised specs of the selected configurations.

    Returns:
        The varying fields, in `RunSpec` field order.
    """
    varying = []
    for name in CONFIGURATION_FIELDS:
        values = {
            normalize_field(name, spec.get(name))
            for spec in specs
            if uses_field(spec["paradigm"], name)
        }
        if len(values) > 1:
            varying.append(name)
    return varying


def compact_label(spec: Mapping[str, Any], fields: Sequence[str]) -> str:
    """Names a configuration by the given fields only.

    Fields the configuration's paradigm cannot set are left out, a default is
    named explicitly (`ansatz paper`), and qubits and layers are written
    together when both are given. The fields are joined with commas, so the
    label fits in a Markdown table cell.

    Args:
        spec: A serialised spec.
        fields: The fields to name, usually `varying_fields` of a selection.

    Returns:
        For example `ansatz trainable_zz, reupload, 6q x 4L`, or the paradigm
        name when no field is left to name.
    """
    paradigm = spec["paradigm"]
    shown = [name for name in fields if uses_field(paradigm, name)]
    together = "n_qubits" in shown and "n_layers" in shown
    tokens = []
    for name in shown:
        if together and name == "n_layers":
            continue
        token = field_token(name, normalize_field(name, spec.get(name)))
        if together and name == "n_qubits":
            token += f" x {field_token('n_layers', spec.get('n_layers'))}"
        tokens.append(token)
    return ", ".join(tokens) or field_token("paradigm", paradigm)


def compact_labels(configurations: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Names each configuration of a selection by the fields that vary in it.

    Configurations with different IDs always differ in a field, so their
    labels differ, unless two values print alike (for example rates that
    differ beyond the printed digits); the `config_id` is then appended.

    Args:
        configurations: Mapping of `config_id` to its serialised spec.

    Returns:
        Mapping of `config_id` to its label.
    """
    fields = varying_fields(list(configurations.values()))
    names = {
        configuration: compact_label(spec, fields)
        for configuration, spec in configurations.items()
    }
    counts = Counter(names.values())
    return {
        configuration: name if counts[name] == 1 else f"{name} [{configuration}]"
        for configuration, name in names.items()
    }


def add_selection_arguments(
    parser: argparse.ArgumentParser, paradigms: bool = False
) -> None:
    """Adds `--study` and the repeatable `--where` to a script's arguments.

    Args:
        parser: The script's parser; `build_filter` takes the parsed
            `study`, `where`, and `paradigm`.
        paradigms: Whether to add a repeatable `--paradigm` too.
    """
    if paradigms:
        parser.add_argument(
            "--paradigm",
            action="append",
            choices=[paradigm.value for paradigm in Paradigm],
            help="only this paradigm (repeatable)",
        )
    parser.add_argument(
        "--study", metavar="NAME", help="only the configurations of this study"
    )
    parser.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="FIELD=VALUE[,VALUE...]",
        help="only configurations whose field has one of the values (none for "
        "an unset field); repeatable, every condition must hold; a field a "
        "paradigm cannot set leaves that paradigm unfiltered",
    )


def build_filter(
    layout: ResultsLayout,
    paradigms: Collection[Paradigm | str] | None = None,
    study: str | None = None,
    where: Sequence[str] = (),
    exclude: Collection[str] = (),
) -> ConfigurationFilter:
    """Builds a filter from command-line style arguments.

    Args:
        layout: Where the study manifest is read from.
        paradigms: The paradigms to keep, or None for every paradigm.
        study: A study name, to keep only its configurations.
        where: `field=value[,value...]` conditions (see `parse_where`).
        exclude: `config_id`s to leave out.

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
        excluded=frozenset(exclude),
    )


def selected_configurations(
    layout: ResultsLayout,
    paradigm: Paradigm | str,
    cohort: str,
    selection: ConfigurationFilter | None = None,
) -> list[str]:
    """Lists the configurations of a paradigm with results that pass a filter.

    Args:
        layout: The results layout to read from.
        paradigm: The paradigm.
        cohort: `val` or `test`, the results that must exist.
        selection: Which configurations to take; None takes every one.

    Returns:
        The sorted `config_id`s.
    """
    available = layout.configs_with_metrics(paradigm, cohort)
    if selection is None:
        return available
    paradigms = frozenset({Paradigm(paradigm)})
    if selection.paradigms is not None:
        paradigms &= selection.paradigms
    return list(
        load_results(
            layout, dataclasses.replace(selection, paradigms=paradigms), cohort
        )
    )


def load_results(
    layout: ResultsLayout, selection: ConfigurationFilter, cohort: str
) -> dict[str, dict[str, Any]]:
    """Reads the results of the selected configurations on one cohort.

    Args:
        layout: The results layout to read from.
        selection: Which configurations to take.
        cohort: `val` or `test`.

    Returns:
        Mapping of `config_id` to its results payload, paradigms in
        `Paradigm` order and configurations sorted within each.
    """
    results: dict[str, dict[str, Any]] = {}
    for paradigm in Paradigm:
        for configuration in layout.configs_with_metrics(paradigm, cohort):
            if not selection.considers(paradigm, configuration):
                continue
            with open(layout.metrics_path(paradigm, configuration, cohort)) as handle:
                payload = json.load(handle)
            if selection.accepts(configuration, payload["configuration"]["spec"]):
                results[configuration] = payload
    return results
