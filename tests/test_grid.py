"""Tests for parameter studies: loading, expansion into runs, shards, manifest.

A study file is refused before anything trains if it names an unknown field,
a value the spec or the registries reject, or two cells with one
configuration. Expansion is deterministic, so every shard process computes
the same run list, and the shards of one count partition it.
"""

import json
import math
from pathlib import Path

import pytest
from conftest import build_spec

from dementia_boost.core.identity import Paradigm, RunSpec, config_id, run_id
from dementia_boost.core.layout import ResultsLayout
from dementia_boost.telemetry.catalog import read_study_manifest
from dementia_boost.telemetry.logger import setup_logger
from dementia_boost.training.grid import (
    Study,
    StudyCollisionError,
    StudyError,
    expand,
    load_study,
    overlapping_studies,
    parse_shard,
    run_pending,
    shard,
    write_study_manifest,
)

TWO_TABLES = """
name = "demo"
seeds = [0, 3]

[fixed]
embedding = "rx"
epochs = 5

[[grid]]
ansatz = ["paper", "hardware_efficient_ring"]
reupload = [false, true]

[[grid]]
n_qubits = [4, 8]
n_layers = [2, 3, 4]
"""


def _write(tmp_path: Path, text: str, name: str = "demo.toml") -> Path:
    """Writes a study file and returns its path."""
    path = tmp_path / name
    path.write_text(text)
    return path


def _backbones() -> dict[int, RunSpec]:
    """Baseline specs standing in for the selected backbones of two folds."""
    return {
        fold: build_spec(Paradigm.BASELINE, fold=fold, seed=10 + fold)
        for fold in (0, 1)
    }


RUNS_PER_CELL = 2 * 3
"""Two folds times the three seeds of `TWO_TABLES`."""


def _study(tmp_path: Path, text: str = TWO_TABLES) -> Study:
    """Loads a study from text."""
    return load_study(str(_write(tmp_path, text)))


class TestLoading:
    """Validates what `load_study` and `expand` refuse before training."""

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ('name = "x"\nseeds = [0, 2]\ncolour = 1\n', "colour"),
            ('name = "x"\nseeds = [0, 2]\n[fixed]\nqubits = 6\n', "qubits"),
            ('name = "x"\nseeds = [0, 2]\n[[grid]]\nseed = [1, 2]\n', "seed"),
            ('name = "x"\nseeds = [2, 2]\n', "seeds"),
            ('name = "x"\nseeds = [0, 2, 4]\n', "seeds"),
            ('name = "../x"\nseeds = [0, 2]\n', "name"),
            ('name = "x"\nseeds = [0, 2]\n[[grid]]\nn_layers = []\n', "n_layers"),
            (
                'name = "x"\nseeds = [0, 2]\n[fixed]\nn_layers = 2\n'
                "[[grid]]\nn_layers = [3]\n",
                "n_layers",
            ),
            ('name = "x"\nseeds = [0, 2]\n[fixed]\nfold = 1\n', "fold"),
            ('name = "x"\nseeds = [0, 2]\nfolds = []\n', "folds"),
            ('name = "x"\nseeds = [0, 2]\nfolds = [1, 1]\n', "folds"),
            ('name = "x"\nseeds = [0, 2]\nfolds = [-1]\n', "folds"),
        ],
    )
    def test_malformed_file_is_refused_on_load(
        self, tmp_path: Path, text: str, message: str
    ) -> None:
        """Unknown keys, identity fields, a bad seed range or fold list, an
        unsafe name, an empty axis, and a field both fixed and varied are
        refused, naming the offending part."""
        with pytest.raises(StudyError, match=message):
            _study(tmp_path, text)

    @pytest.mark.parametrize(
        "line",
        [
            'head = "tanh_bottleneck"',
            'embedding = "no_such_embedding"',
            'ansatz = "no_such_ansatz"',
        ],
    )
    def test_value_the_spec_or_registries_reject_is_refused(
        self, tmp_path: Path, line: str
    ) -> None:
        """A field the paradigm forbids or an unregistered circuit is refused
        when the runs are expanded, before any run trains."""
        study = _study(tmp_path, f'name = "x"\nseeds = [0, 2]\n[fixed]\n{line}\n')
        with pytest.raises(StudyError):
            expand(study, _backbones())

    def test_fold_without_a_backbone_is_refused(self, tmp_path: Path) -> None:
        """A study naming a fold the split does not have cannot be expanded."""
        study = _study(tmp_path, 'name = "x"\nseeds = [0, 2]\nfolds = [0, 4]\n')
        with pytest.raises(StudyError, match=r"\[4\]"):
            expand(study, _backbones())

    def test_two_tables_giving_one_configuration_are_refused(
        self, tmp_path: Path
    ) -> None:
        """A cell reached by two `[[grid]]` tables would train its runs twice
        in one shard list."""
        study = _study(
            tmp_path,
            'name = "x"\nseeds = [0, 2]\n'
            "[[grid]]\nn_layers = [2, 3]\n[[grid]]\nn_layers = [3, 4]\n",
        )
        with pytest.raises(StudyError, match="same configuration"):
            expand(study, _backbones())


class TestExpansion:
    """Validates the run list a study expands into."""

    def test_run_count_ids_and_fixed_fields(self, tmp_path: Path) -> None:
        """Runs are the sum over tables of the product of the axis lengths,
        times the folds and seeds; every run is distinct, each cell is one
        configuration across its folds and seeds, and the fixed fields are in
        every spec."""
        specs = expand(_study(tmp_path), _backbones())

        assert len(specs) == (2 * 2 + 2 * 3) * RUNS_PER_CELL
        assert len({run_id(spec) for spec in specs}) == len(specs)
        assert len({config_id(spec) for spec in specs}) == len(specs) // RUNS_PER_CELL
        assert all(spec.embedding == "rx" and spec.epochs == 5 for spec in specs)

    def test_each_fold_runs_on_its_own_backbone(self, tmp_path: Path) -> None:
        """A run of fold i is built on fold i's backbone and records fold i."""
        backbones = _backbones()
        for spec in expand(_study(tmp_path), backbones):
            assert spec.fold is not None
            assert spec.backbone_id == run_id(backbones[spec.fold])

    def test_order_is_tables_then_cells_then_folds_then_seeds(
        self, tmp_path: Path
    ) -> None:
        """Tables in file order, cells in factorial order, then folds and seeds
        ascending, and the same list on every expansion, so every shard
        process agrees."""
        study = _study(tmp_path)
        specs = expand(study, _backbones())

        assert specs == expand(study, _backbones())
        assert [(spec.fold, spec.seed) for spec in specs[:6]] == [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 1),
            (1, 2),
        ]
        first_cells = [
            (spec.ansatz, spec.reupload)
            for spec in specs[: 4 * RUNS_PER_CELL : RUNS_PER_CELL]
        ]
        assert first_cells == [
            (None, None),
            (None, True),
            ("hardware_efficient_ring", None),
            ("hardware_efficient_ring", True),
        ]
        second_table = specs[4 * RUNS_PER_CELL :: RUNS_PER_CELL]
        assert [(spec.n_qubits, spec.n_layers) for spec in second_table][:2] == [
            (4, 2),
            (4, 3),
        ]

    def test_folds_key_restricts_the_folds(self, tmp_path: Path) -> None:
        """A study naming folds runs only on those, for a pilot or a re-run."""
        study = _study(tmp_path, 'name = "x"\nseeds = [0, 2]\nfolds = [1]\n')
        specs = expand(study, _backbones())
        assert [(spec.fold, spec.seed) for spec in specs] == [(1, 0), (1, 1)]

    def test_study_without_grid_tables_is_one_cell(self, tmp_path: Path) -> None:
        """A study with only fixed fields (a confirmation run) is one cell."""
        study = _study(tmp_path, 'name = "x"\nseeds = [0, 4]\n[fixed]\nn_qubits = 4\n')
        specs = expand(study, _backbones())
        assert [spec.seed for spec in specs] == [0, 1, 2, 3, 0, 1, 2, 3]
        assert len({config_id(spec) for spec in specs}) == 1
        assert {spec.n_qubits for spec in specs} == {4}


class TestShards:
    """Validates `parse_shard` and `shard`."""

    @pytest.mark.parametrize("count", [1, 3, 7, 40])
    def test_shards_partition_the_run_list(self, tmp_path: Path, count: int) -> None:
        """The k shards are disjoint and together hold every run once."""
        specs = expand(_study(tmp_path), _backbones())
        parts = [shard(specs, index, count) for index in range(count)]

        ids = [run_id(spec) for part in parts for spec in part]
        assert sorted(ids) == sorted(run_id(spec) for spec in specs)
        assert max(len(part) for part in parts) == math.ceil(len(specs) / count)

    def test_round_robin_spreads_each_cell_over_the_shards(
        self, tmp_path: Path
    ) -> None:
        """Run j goes to shard j mod k, so consecutive runs of one cell land on
        different shards."""
        specs = expand(_study(tmp_path), _backbones())
        assert shard(specs, 1, 3) == specs[1::3]

    @pytest.mark.parametrize("text", ["0/0", "3/3", "-1/2", "1", "a/b", "1/2/3"])
    def test_bad_shard_is_refused(self, text: str) -> None:
        """Only `i/k` with 0 <= i < k is a shard."""
        with pytest.raises(ValueError):
            parse_shard(text)

    def test_shard_is_parsed(self) -> None:
        """`2/8` is shard 2 of 8."""
        assert parse_shard("2/8") == (2, 8)


class TestRunPending:
    """Validates the loop that trains a shard's runs."""

    def test_only_the_runs_without_a_checkpoint_are_trained(
        self, tmp_path: Path
    ) -> None:
        """A restarted shard trains exactly the runs whose checkpoint is
        missing, in list order."""
        layout = ResultsLayout(str(tmp_path / "results"))
        specs = expand(_study(tmp_path), _backbones())[:6]
        for spec in specs[::2]:
            path = Path(layout.checkpoint_path(spec))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"done")
        trained: list[RunSpec] = []

        result = run_pending(
            specs, layout, trained.append, setup_logger("test_grid_pending")
        )

        assert trained == specs[1::2]
        assert result == specs[1::2]


class TestOverlap:
    """Validates the report of configurations shared with other studies."""

    def test_cells_shared_with_another_study_are_named(self, tmp_path: Path) -> None:
        """Two studies listing one configuration would train its runs twice if
        launched together; the other study and the shared ID are reported."""
        layout = ResultsLayout(str(tmp_path / "results"))
        first = _study(tmp_path)
        first_specs = expand(first, _backbones())
        write_study_manifest(first, _backbones(), first_specs, layout)

        second = _study(
            tmp_path,
            'name = "other"\nseeds = [0, 3]\n[fixed]\nembedding = "rx"\nepochs = 5\n'
            "[[grid]]\nn_layers = [4, 5]\n",
        )
        second_specs = expand(second, _backbones())

        shared = config_id(second_specs[0])
        assert overlapping_studies(second.name, second_specs, layout) == {
            "demo": [shared]
        }
        assert overlapping_studies(first.name, first_specs, layout) == {}


class TestManifest:
    """Validates the study manifest."""

    def test_round_trip_records_the_cells(self, tmp_path: Path) -> None:
        """The manifest names the study, its file, split, folds and their
        backbones, and seeds, and per cell its configuration and the values
        its table varies."""
        layout = ResultsLayout(str(tmp_path / "results"))
        study = _study(tmp_path)
        specs = expand(study, _backbones())

        write_study_manifest(study, _backbones(), specs, layout)
        manifest = read_study_manifest("demo", layout)

        assert manifest["name"] == "demo"
        assert manifest["text"] == TWO_TABLES
        assert manifest["seeds"] == [0, 3]
        assert manifest["folds"] == [0, 1]
        assert manifest["backbones"] == {
            str(fold): run_id(spec) for fold, spec in _backbones().items()
        }
        assert manifest["split_id"] == _backbones()[0].split_id
        assert [cell["config_id"] for cell in manifest["cells"]] == [
            config_id(spec) for spec in specs[::RUNS_PER_CELL]
        ]
        assert manifest["cells"][0]["varied"] == {"ansatz": "paper", "reupload": False}
        assert manifest["cells"][-1]["varied"] == {"n_qubits": 8, "n_layers": 4}

    def test_same_study_again_is_accepted(self, tmp_path: Path) -> None:
        """Every shard writes the manifest when it starts; the same study is
        accepted and the file is unchanged."""
        layout = ResultsLayout(str(tmp_path / "results"))
        study = _study(tmp_path)
        specs = expand(study, _backbones())
        write_study_manifest(study, _backbones(), specs, layout)
        path = Path(layout.study_manifest_path("demo"))
        before = path.read_text()

        write_study_manifest(study, _backbones(), specs, layout)

        assert path.read_text() == before
        assert json.loads(before)["name"] == "demo"

    def test_different_study_under_the_same_name_is_refused(
        self, tmp_path: Path
    ) -> None:
        """A changed grid under an existing name would make the manifest lie
        about the runs it lists; rename the study instead."""
        layout = ResultsLayout(str(tmp_path / "results"))
        study = _study(tmp_path)
        write_study_manifest(study, _backbones(), expand(study, _backbones()), layout)

        changed = _study(tmp_path, TWO_TABLES.replace("epochs = 5", "epochs = 6"))
        with pytest.raises(StudyCollisionError, match="demo"):
            write_study_manifest(
                changed, _backbones(), expand(changed, _backbones()), layout
            )
