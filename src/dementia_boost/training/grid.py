"""Parameter studies of the Qiskit QTL head: study files, runs, shards, manifest.

A study is a TOML file, committed under `configs/studies/`, that names the
runs of one stage of the parameter search:

    name = "lr_search"
    seeds = [0, 20]                  # half-open range, seeds 0 to 19 per fold
    folds = [0, 1, 2, 3, 4]          # optional; every fold of the split if left out

    [fixed]                          # fields shared by every cell
    n_qubits = 6

    [[grid]]                         # one factorial; several tables are a union
    quantum_lr = [1e-4, 1e-3, 1e-2]

Keys of the tables are `RunSpec` field names. Fields the file does not set keep
the values of the reference configuration (`build_qiskit_qtl_spec`). A cell is
one combination of the values of a `[[grid]]` table; a study without `[[grid]]`
tables is one cell. Every cell runs every seed on every fold, each fold on its
own backbone.

`expand` turns a study into its runs in a fixed order (tables in file order,
cells in factorial order, then folds and seeds ascending), so every process
computes the same list, and `shard` gives process i of k every k-th run of it
(round-robin), so the shards are disjoint and each holds a share of every cell.
A killed shard is restarted with the same `i/k`; finished runs are skipped
because their checkpoints exist. Every shard running at the same time must use
the same k.

The study manifest (`<results>/studies/<name>.json`) records the study file,
the split, the folds and each fold's backbone, the seeds, and per cell its
`config_id` and the values its table varies, so analysis can select the
configurations of a study.
"""

import argparse
import dataclasses
import glob
import itertools
import json
import os
import re
import statistics
import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
from logging import Logger
from typing import Any

from dementia_boost.core.atomic import atomic_path
from dementia_boost.core.identity import (
    RunSpec,
    config_id,
    label,
    run_id,
    short_hash,
)
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.models.quantum_cnn import BLOCKS, EMBEDDINGS
from dementia_boost.telemetry.metrics import MetricsAnalyzer
from dementia_boost.training.qiskit_run import build_qiskit_qtl_spec

TOP_LEVEL_KEYS: frozenset[str] = frozenset({"name", "seeds", "folds", "fixed", "grid"})
IDENTITY_FIELDS: frozenset[str] = frozenset(
    {"paradigm", "seed", "fold", "split_id", "backbone_id"}
)
STUDY_FIELDS: frozenset[str] = (
    frozenset(field.name for field in dataclasses.fields(RunSpec)) - IDENTITY_FIELDS
)
_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
_SHARD_PATTERN = re.compile(r"(\d+)/(\d+)")


class StudyError(ValueError):
    """Raised when a study file cannot describe a valid set of runs."""


class StudyCollisionError(ValueError):
    """Raised when a study name already belongs to a different study."""


@dataclasses.dataclass(frozen=True)
class Study:
    """A parsed and validated study file.

    Attributes:
        name: The study name, also the file name of its manifest.
        seeds: The seeds every cell runs on every fold, in ascending order.
        fixed: Fields shared by every cell.
        grids: One mapping per `[[grid]]` table, from field name to its
            values, in file order.
        text: The study file as read, kept in the manifest.
        folds: The folds every cell runs on, ascending, or None for every fold
            of the split.
    """

    name: str
    seeds: range
    fixed: Mapping[str, Any]
    grids: tuple[Mapping[str, tuple[Any, ...]], ...]
    text: str
    folds: tuple[int, ...] | None = None

    def cells(self) -> list[dict[str, Any]]:
        """Lists the cells: per cell, the values its `[[grid]]` table varies.

        Returns:
            The varied values of each cell, tables in file order and cells in
            factorial order (the last key of a table varies fastest). A study
            without tables has one cell with nothing varied.
        """
        if not self.grids:
            return [{}]
        return [
            dict(zip(grid, values, strict=True))
            for grid in self.grids
            for values in itertools.product(*grid.values())
        ]


def load_study(path: str) -> Study:
    """Reads and validates a study file.

    Checks the structure only; the values are checked against the spec and
    the circuit registries by `expand`, which needs the backbone.

    Args:
        path: Path of the TOML study file.

    Returns:
        The study.

    Raises:
        StudyError: If the file is not valid TOML, has an unknown key, sets an
            identity field (`paradigm`, `seed`, `fold`, `split_id`,
            `backbone_id`) in a table, has a bad name, seed range, or fold
            list, has an empty axis, or sets a field both in `[fixed]` and in
            a `[[grid]]` table.
    """
    with open(path, "rb") as handle:
        raw = handle.read()
    text = raw.decode()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise StudyError(f"{path} is not valid TOML: {error}") from error

    unknown = sorted(set(data) - TOP_LEVEL_KEYS)
    if unknown:
        raise StudyError(f"Unknown top-level keys in {path}: {unknown}.")

    name = data.get("name")
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise StudyError(
            f"The study name must be letters, digits, '_' or '-', got {name!r}."
        )

    seeds = _seed_range(data.get("seeds"))
    fixed = data.get("fixed", {})
    _check_fields(fixed, "[fixed]")

    grids = []
    for position, table in enumerate(data.get("grid", []), start=1):
        where = f"[[grid]] table {position}"
        _check_fields(table, where)
        for field, values in table.items():
            if not isinstance(values, list) or not values:
                raise StudyError(f"{field} in {where} must be a non-empty list.")
            if field in fixed:
                raise StudyError(f"{field} is set in [fixed] and varied in {where}.")
        grids.append({field: tuple(values) for field, values in table.items()})

    return Study(
        name=name,
        seeds=seeds,
        fixed=fixed,
        grids=tuple(grids),
        text=text,
        folds=_fold_list(data.get("folds")),
    )


def study_folds(study: Study, available: Collection[int]) -> list[int]:
    """Lists the folds a study runs on.

    Args:
        study: The study.
        available: The folds that can be run: the folds of the split, or the
            folds with a selected backbone (a mapping of backbones by fold
            gives its keys).

    Returns:
        The study's folds, or every available fold if it names none, ascending.

    Raises:
        StudyError: If the study names a fold that is not available.
    """
    if study.folds is None:
        return sorted(available)
    missing = [fold for fold in study.folds if fold not in available]
    if missing:
        raise StudyError(
            f"Study {study.name!r} names folds {missing} that are not available; "
            f"the folds are {sorted(available)}."
        )
    return list(study.folds)


def expand(study: Study, backbones: Mapping[int, RunSpec]) -> list[RunSpec]:
    """Expands a study into the specifications of its runs.

    Args:
        study: The study.
        backbones: The selected backbone of each fold; the heads of a fold are
            built on its backbone.

    Returns:
        One spec per cell, fold, and seed: cells in `Study.cells` order, then
        folds ascending, then seeds ascending.

    Raises:
        StudyError: If the study names a fold without a backbone, or a cell is
            not a valid Qiskit QTL spec (for example a field the paradigm
            forbids), names an unregistered embedding or Ansatz, or has the
            same configuration as an earlier cell.
    """
    folds = study_folds(study, backbones)
    specs = []
    seen: dict[str, dict[str, Any]] = {}
    for varied in study.cells():
        fields = {**study.fixed, **varied}
        _check_registries(fields, varied)
        try:
            cell = [
                build_qiskit_qtl_spec(seed, backbones[fold], **fields)
                for fold in folds
                for seed in study.seeds
            ]
        except (TypeError, ValueError) as error:
            raise StudyError(
                f"Cell {varied or fields} is not valid: {error}"
            ) from error

        configuration = config_id(cell[0])
        if configuration in seen:
            raise StudyError(
                f"Cells {seen[configuration]} and {varied} give the same "
                f"configuration {configuration}."
            )
        seen[configuration] = varied
        specs.extend(cell)
    return specs


def parse_shard(text: str) -> tuple[int, int]:
    """Parses a shard written as `i/k`.

    Args:
        text: The shard, for example `2/8` for shard 2 of 8.

    Returns:
        The pair `(index, count)`.

    Raises:
        ValueError: If the text is not `i/k` with `0 <= i < k`.
    """
    match = _SHARD_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(f"A shard is written i/k, got {text!r}.")
    index, count = int(match.group(1)), int(match.group(2))
    if not 0 <= index < count:
        raise ValueError(f"A shard i/k needs 0 <= i < k, got {text!r}.")
    return index, count


def shard_argument(text: str) -> tuple[int, int]:
    """Parses a `--shard i/k` command-line value, for argparse's `type`.

    Args:
        text: The argument as typed, `i/k`.

    Returns:
        The pair `(index, count)`.

    Raises:
        argparse.ArgumentTypeError: If the text is not a valid shard.
    """
    try:
        return parse_shard(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def shard(specs: Sequence[RunSpec], index: int, count: int) -> list[RunSpec]:
    """Selects the runs of one shard, round-robin.

    Run j of the list goes to shard `j mod count`, so the shards are disjoint,
    together hold every run, and each gets a share of every cell.

    Args:
        specs: The full run list, as `expand` returns it.
        index: The shard, from 0 to `count - 1`.
        count: The number of shards.

    Returns:
        The runs of the shard, in list order.

    Raises:
        ValueError: If `index` is not in `[0, count)`.
    """
    if not 0 <= index < count:
        raise ValueError(f"Shard {index} does not exist among {count} shards.")
    return list(specs[index::count])


def study_manifest(
    study: Study, backbones: Mapping[int, RunSpec], specs: Sequence[RunSpec]
) -> dict[str, Any]:
    """Builds the manifest of a study.

    Args:
        study: The study.
        backbones: The selected backbone of each fold.
        specs: The runs, as `expand` returns them for this study and backbones.

    Returns:
        The study name, a hash and the text of its file, the `split_id`, the
        folds, each fold's backbone `run_id` (keys are the fold numbers as
        strings), the seed range `[start, stop)`, and per cell its `config_id`
        and the values its table varies.
    """
    folds = study_folds(study, backbones)
    per_cell = len(folds) * len(study.seeds)
    return {
        "name": study.name,
        "study_hash": short_hash({"text": study.text}),
        "text": study.text,
        "split_id": backbones[folds[0]].split_id,
        "folds": folds,
        "backbones": {str(fold): run_id(backbones[fold]) for fold in folds},
        "seeds": [study.seeds.start, study.seeds.stop],
        "cells": [
            {"config_id": config_id(specs[position * per_cell]), "varied": varied}
            for position, varied in enumerate(study.cells())
        ],
    }


def write_study_manifest(
    study: Study,
    backbones: Mapping[int, RunSpec],
    specs: Sequence[RunSpec],
    layout: ResultsLayout,
) -> None:
    """Writes the study manifest, atomically, unless the same one exists.

    Every shard writes it when it starts, so an identical existing manifest
    is left as it is.

    Args:
        study: The study.
        backbones: The selected backbone of each fold.
        specs: The runs, as `expand` returns them.
        layout: Where the manifest is written.

    Raises:
        StudyCollisionError: If a manifest with this name exists for a
            different study file or other backbones.
    """
    payload = study_manifest(study, backbones, specs)
    path = layout.study_manifest_path(study.name)

    if os.path.exists(path):
        existing = read_study_manifest(study.name, layout)
        if existing != payload:
            raise StudyCollisionError(
                f"Study {study.name!r} already exists at {path} for a different "
                "study file or other backbones. Give the changed study a new name."
            )
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with atomic_path(path) as temp_path, open(temp_path, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def read_study_manifest(name: str, layout: ResultsLayout) -> dict[str, Any]:
    """Reads the manifest of a study.

    Args:
        name: The study name.
        layout: Where the manifest was written.

    Returns:
        The manifest, as `study_manifest` builds it.
    """
    with open(layout.study_manifest_path(name)) as handle:
        return json.load(handle)


def run_pending(
    specs: Sequence[RunSpec],
    layout: ResultsLayout,
    train: Callable[[RunSpec], object],
    logger: Logger,
) -> list[RunSpec]:
    """Trains the runs whose checkpoint does not exist yet, in list order.

    This is what makes a killed shard restartable: started again with the
    same arguments, it skips every finished run and trains the rest. A run
    killed before its checkpoint was written is trained again from the start.

    Args:
        specs: The runs of one shard.
        layout: Where the checkpoints are looked up.
        train: Trains one run and writes its checkpoint.
        logger: Logger of the skipped runs.

    Returns:
        The runs that were trained.
    """
    trained = []
    for spec in specs:
        if layout.is_done(spec):
            logger.info(f"Skipping {label(spec)}: its checkpoint exists.")
            continue
        train(spec)
        trained.append(spec)
    return trained


def overlapping_studies(
    name: str, specs: Sequence[RunSpec], layout: ResultsLayout
) -> dict[str, list[str]]:
    """Finds the configurations a study shares with other recorded studies.

    Two studies listing one configuration would train its runs twice if their
    shards ran at the same time (safe, since the checkpoint write is atomic,
    but wasted time). Studies run one after the other share finished runs
    instead, which the skip check handles.

    Args:
        name: The study's own name, left out of the search.
        specs: The study's runs, as `expand` returns them.
        layout: Where the other studies' manifests are.

    Returns:
        Per other study with a shared configuration, the shared `config_id`s
        in sorted order. Studies without a manifest yet are not seen.
    """
    own = {config_id(spec) for spec in specs}
    directory = os.path.dirname(layout.study_manifest_path(name))
    shared = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        other = os.path.splitext(os.path.basename(path))[0]
        if other == name:
            continue
        with open(path) as handle:
            cells = json.load(handle)["cells"]
        common = sorted(own & {cell["config_id"] for cell in cells})
        if common:
            shared[other] = common
    return shared


def finished_run_seconds(
    specs: Sequence[RunSpec], layout: ResultsLayout
) -> dict[str, float]:
    """Measures the median training time of the finished runs of each cell.

    Args:
        specs: The runs of a study.
        layout: Where the histories are.

    Returns:
        Per `config_id` with at least one finished run, the median over its
        finished runs of the summed epoch durations (`duration_s`), in
        seconds. A history without a checkpoint (a killed run) is left out.
    """
    durations: dict[str, list[float]] = {}
    for spec in specs:
        if not layout.is_done(spec):
            continue
        history = MetricsAnalyzer.load_history(layout.history_path(spec))
        seconds = sum(record.duration_s for record in history.epochs)
        durations.setdefault(config_id(spec), []).append(seconds)
    return {
        configuration: statistics.median(values)
        for configuration, values in durations.items()
    }


def _seed_range(value: Any) -> range:
    """Checks a `[start, stop)` seed pair and returns its range.

    Args:
        value: The `seeds` value of the file.

    Returns:
        The seeds as a range.

    Raises:
        StudyError: If the value is not two integers with `0 <= start < stop`.
    """
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(type(bound) is int for bound in value)
        or not 0 <= value[0] < value[1]
    ):
        raise StudyError(
            f"seeds must be [start, stop) with 0 <= start < stop, got {value!r}."
        )
    return range(value[0], value[1])


def _fold_list(value: Any) -> tuple[int, ...] | None:
    """Checks the optional `folds` list and returns it sorted.

    Args:
        value: The `folds` value of the file, or None when it is left out.

    Returns:
        The folds in ascending order, or None for every fold of the split.

    Raises:
        StudyError: If the value is not a non-empty list of distinct
            non-negative integers.
    """
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not value
        or not all(type(fold) is int and fold >= 0 for fold in value)
        or len(set(value)) != len(value)
    ):
        raise StudyError(
            f"folds must be a non-empty list of distinct fold numbers, got {value!r}."
        )
    return tuple(sorted(value))


def _check_fields(table: Any, where: str) -> None:
    """Checks that a table only sets fields a study may set.

    Args:
        table: The `[fixed]` or `[[grid]]` table.
        where: The table's name, for the error message.

    Raises:
        StudyError: If the table is not a table, or sets an unknown or
            identity field.
    """
    if not isinstance(table, dict):
        raise StudyError(f"{where} must be a table.")
    unknown = sorted(set(table) - STUDY_FIELDS)
    if unknown:
        raise StudyError(
            f"{where} sets fields a study cannot set: {unknown}. Allowed: "
            f"{sorted(STUDY_FIELDS)}."
        )


def _check_registries(fields: Mapping[str, Any], varied: Mapping[str, Any]) -> None:
    """Checks that a cell names a registered embedding and Ansatz.

    Args:
        fields: All fields of the cell.
        varied: The cell's varied values, for the error message.

    Raises:
        StudyError: If the embedding or the Ansatz is not registered.
    """
    for field, registry in (("embedding", EMBEDDINGS), ("ansatz", BLOCKS)):
        if field in fields and fields[field] not in registry:
            raise StudyError(
                f"Cell {varied or fields}: {field} {fields[field]!r} is not one "
                f"of {sorted(registry)}."
            )
