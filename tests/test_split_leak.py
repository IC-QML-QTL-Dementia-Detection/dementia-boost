"""Tests for the ETL outputs: patient-level leakage, the split manifest, and the
saved slices.

Each ETL test drives the public `OasisDataProcessor.process_and_save` on a tiny
synthetic raw folder and inspects the `dev/` and `test/` directories and the
manifest it writes. Twelve subjects allow two folds.

Regression coverage
-------------------
- Stale files from an earlier ETL run left a subject in both cohorts.
- The split depended on the per-process string hash seed.
- The split depended on the global NumPy RNG state.
- Subjects missing from one source, or unreadable volumes, were dropped
  without a trace instead of being listed with a reason.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from dementia_boost.data import data_processor, split
from dementia_boost.data.cohort_audit import find_shared_subjects, list_cohort_subjects
from dementia_boost.data.data_processor import OasisDataProcessor
from dementia_boost.data.split import FoldSplit
from dementia_boost.data.split_manifest import compute_split_id

_N_SUBJECTS = 12
_N_FOLDS = 2
_CSV_HEADER = "Subject ID,MRI ID,Group,Visit\n"


def _write_volume(raw_dir: Path, visit: str, shape: tuple[int, ...], seed: int) -> None:
    """Writes one synthetic NIfTI/HDR volume under `raw_dir/<visit>/RAW`.

    Args:
        raw_dir: Raw data root.
        visit: Visit folder name, for example `OAS2_0001_MR1`.
        shape: Volume shape; anything other than 3D is skipped by the ETL.
        seed: Seed of the generator that fills the volume.
    """
    raw_path = raw_dir / visit / "RAW"
    raw_path.mkdir(parents=True)
    volume = np.random.default_rng(seed).random(shape).astype(np.float32)
    nib.Nifti1Pair(volume, np.eye(4)).to_filename(str(raw_path / "mpr-1.nifti.hdr"))


def _build_raw(
    raw_dir: Path,
    csv_only: tuple[str, ...] = (),
    raw_only: tuple[str, ...] = (),
    bad_volume: tuple[str, ...] = (),
) -> Path:
    """Writes a synthetic raw folder and its CSV with alternating labels.

    Args:
        raw_dir: Directory that becomes the raw data root.
        csv_only: Extra subjects with a CSV row but no raw folder.
        raw_only: Extra subjects with a raw folder but no CSV row.
        bad_volume: Extra subjects whose only volume is 2D, so it is skipped.

    Returns:
        The path of the written metadata CSV.
    """
    rows = []
    for i in range(1, _N_SUBJECTS + 1):
        subject = f"OAS2_{i:04d}"
        group = "Demented" if i % 2 else "Nondemented"
        rows.append(f"{subject},{subject}_MR1,{group},1")
        _write_volume(raw_dir, f"{subject}_MR1", (4, 8, 8), i)
    for subject in csv_only:
        rows.append(f"{subject},{subject}_MR1,Demented,1")
    for subject in raw_only:
        _write_volume(raw_dir, f"{subject}_MR1", (4, 8, 8), 99)
    for subject in bad_volume:
        rows.append(f"{subject},{subject}_MR1,Demented,1")
        _write_volume(raw_dir, f"{subject}_MR1", (8, 8), 98)
    csv_path = raw_dir / "demographics.csv"
    csv_path.write_text(_CSV_HEADER + "\n".join(rows) + "\n")
    return csv_path


def _processor(
    root: Path, monkeypatch: pytest.MonkeyPatch, **raw_options: tuple[str, ...]
) -> OasisDataProcessor:
    """Builds a processor whose raw and processed roots live under `root`.

    Args:
        root: Temporary directory holding `raw/` and `results/`.
        monkeypatch: pytest fixture used to redirect the class path constants.
        **raw_options: Extra raw-folder cases passed to `_build_raw`.

    Returns:
        A processor reading `root/raw` and writing `root/results`.
    """
    raw_dir = root / "raw"
    csv_path = _build_raw(raw_dir, **raw_options)
    monkeypatch.setattr(OasisDataProcessor, "RAW_PATH", str(raw_dir))
    monkeypatch.setattr(OasisDataProcessor, "PROCESSED_PATH", str(root / "results"))
    return OasisDataProcessor(csv_path=str(csv_path))


def _assignment(results_dir: Path) -> dict[str, set[str]]:
    """Reads which subjects sit in each directory.

    Args:
        results_dir: Directory holding the `dev/` and `test/` folders.

    Returns:
        Mapping of directory name to its subjects.
    """
    return {
        name: list_cohort_subjects(str(results_dir / name)) for name in ("dev", "test")
    }


def _run(processor: OasisDataProcessor, seed: int, **options) -> None:
    """Runs the ETL with two folds, the most twelve subjects allow."""
    processor.process_and_save(seed=seed, n_folds=_N_FOLDS, **options)


def test_second_run_with_other_seed_leaves_directories_disjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ETL runs with different seeds must not leave a subject in both
    `dev/` and `test/`."""
    processor = _processor(tmp_path, monkeypatch)
    _run(processor, seed=0)
    first = _assignment(tmp_path / "results")
    _run(processor, seed=4)
    directories = _assignment(tmp_path / "results")

    assert first["test"] != directories["test"], (
        "the two seeds must assign differently, or this test proves nothing"
    )
    assert find_shared_subjects(directories) == {}


def test_split_is_identical_across_hash_seeds() -> None:
    """The same seed must give the same test cohort and folds in processes
    with different string hashes. Each process loads only `split.py`, whose
    imports are standard library, so the check takes a fraction of a second."""
    script = textwrap.dedent(
        """
        import importlib.util
        import json
        import sys

        spec = importlib.util.spec_from_file_location("split", sys.argv[1])
        module = importlib.util.module_from_spec(spec)
        sys.modules["split"] = module
        spec.loader.exec_module(module)

        labels = {f"OAS2_{i:04d}": i % 2 for i in range(1, 41)}
        scheme = module.split_folds(
            labels, 5, 0.3, 42, manual_train=["OAS2_0001", "OAS2_0002"]
        )
        print(json.dumps([scheme.test, scheme.folds, scheme.train_only]))
        """
    )
    outputs = [
        subprocess.run(
            [sys.executable, "-c", script, str(split.__file__)],
            check=True,
            env={"PYTHONHASHSEED": hash_seed, "PATH": ""},
            capture_output=True,
            text=True,
        ).stdout
        for hash_seed in ("1", "2")
    ]

    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0])[0]


def test_etl_leaves_global_rng_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ETL must neither read nor reseed the global NumPy RNG."""
    processor = _processor(tmp_path, monkeypatch)
    np.random.seed(12345)
    expected_next = np.random.rand()
    np.random.seed(12345)

    _run(processor, seed=42)

    assert np.random.rand() == expected_next


def _file_set(results_dir: Path) -> set[str]:
    """Lists every slice file as `<directory>/<name>`."""
    return {
        f"{path.parent.name}/{path.name}"
        for path in results_dir.glob("*/*")
        if path.parent.name in ("dev", "test")
    }


def _manifest(results_dir: Path) -> dict:
    """Loads the split manifest written next to the cohorts."""
    return json.loads((results_dir / "split_manifest.json").read_text())


def test_stale_file_in_the_other_directory_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dev subject's file planted in `test/` must be gone after the ETL."""
    processor = _processor(tmp_path, monkeypatch)
    results = tmp_path / "results"
    _run(processor, seed=0)
    dev_file = next((results / "dev").glob("*.pt"))
    planted = results / "test" / dev_file.name
    planted.write_bytes(dev_file.read_bytes())

    _run(processor, seed=0)

    assert not planted.exists()
    assert find_shared_subjects(_assignment(results)) == {}


def test_foreign_files_and_directories_survive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only `.pt` files are owned by the ETL; other files stay untouched."""
    processor = _processor(tmp_path, monkeypatch)
    results = tmp_path / "results"
    _run(processor, seed=0)
    note = results / "dev" / "notes.txt"
    note.write_text("keep me")

    _run(processor, seed=4)

    assert note.read_text() == "keep me"


def test_rerun_gives_identical_files_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running the ETL twice with the same arguments changes nothing."""
    processor = _processor(tmp_path, monkeypatch)
    results = tmp_path / "results"
    _run(processor, seed=3)
    files = _file_set(results)
    manifest_bytes = (results / "split_manifest.json").read_bytes()

    _run(processor, seed=3)

    assert _file_set(results) == files
    assert (results / "split_manifest.json").read_bytes() == manifest_bytes


def test_interrupted_etl_keeps_previous_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure while writing must leave the previous files and manifest intact."""
    processor = _processor(tmp_path, monkeypatch)
    results = tmp_path / "results"
    _run(processor, seed=0)
    files = _file_set(results)
    manifest_bytes = (results / "split_manifest.json").read_bytes()

    real_save = torch.save
    calls = {"n": 0}

    def failing_save(*args, **kwargs) -> None:
        calls["n"] += 1
        if calls["n"] == 5:
            raise OSError("disk full")
        real_save(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(data_processor.torch, "save", failing_save)
        with pytest.raises(OSError, match="disk full"):
            _run(processor, seed=4)

    assert _file_set(results) == files
    assert (results / "split_manifest.json").read_bytes() == manifest_bytes
    assert not (results / ".staging").exists()


def test_saved_tensor_is_the_central_axial_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each visit is saved as its middle slice along the first axis, shape
    `(1, H, W)`, with the subject's label."""
    processor = _processor(tmp_path, monkeypatch)
    _run(processor, seed=0)

    (saved,) = (tmp_path / "results").glob("*/OAS2_0001_MR1_mpr-1.pt")
    tensor, label = torch.load(saved, weights_only=True)

    volume = np.random.default_rng(1).random((4, 8, 8)).astype(np.float32)
    assert tensor.shape == (1, 8, 8)
    assert torch.equal(tensor[0], torch.from_numpy(volume[2]))
    assert label == 1


def test_split_id_depends_only_on_the_assignment() -> None:
    """The ID is stable for one assignment and changes when a subject moves
    to another fold or to test."""
    base = FoldSplit(test=["d"], folds=[["a"], ["b"]], train_only=["c"])
    same = FoldSplit(test=["d"], folds=[["a"], ["b"]], train_only=["c"])
    other_fold = FoldSplit(test=["d"], folds=[["b"], ["a"]], train_only=["c"])
    to_test = FoldSplit(test=["a", "d"], folds=[[], ["b"]], train_only=["c"])

    assert compute_split_id(base) == compute_split_id(same)
    assert compute_split_id(base) != compute_split_id(other_fold)
    assert compute_split_id(base) != compute_split_id(to_test)


def test_manifest_records_assignment_exclusions_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest lists every subject with its directory and fold, every
    exclusion with a reason, and the settings."""
    processor = _processor(
        tmp_path,
        monkeypatch,
        csv_only=("OAS2_0050",),
        raw_only=("OAS2_0060",),
        bad_volume=("OAS2_0070",),
    )
    results = tmp_path / "results"
    _run(processor, seed=0, manual_train_ids=["OAS2_0001"])

    manifest = _manifest(results)
    directories = _assignment(results)
    subjects = manifest["subjects"]

    assert manifest["seed"] == 0
    assert manifest["n_folds"] == _N_FOLDS
    assert manifest["manual_train_ids"] == ["OAS2_0001"]
    assert manifest["manual_test_ids"] == []
    assert {s: info["directory"] for s, info in subjects.items()} == {
        s: name for name, members in directories.items() for s in members
    }
    assert subjects["OAS2_0001"]["fold"] is None
    for index, fold in enumerate(manifest["folds"]):
        assert all(subjects[s]["fold"] == index for s in fold)
    assert all(info["n_files"] == 1 for info in subjects.values())
    assert set(manifest["excluded"]) == {"OAS2_0050", "OAS2_0060", "OAS2_0070"}
    assert "raw" in manifest["excluded"]["OAS2_0050"].lower()
    assert "csv" in manifest["excluded"]["OAS2_0060"].lower()
    assert "3d" in manifest["excluded"]["OAS2_0070"].lower()
    assert [item["file"] for item in manifest["skipped_files"]] == [
        "OAS2_0070_MR1/RAW/mpr-1.nifti.hdr"
    ]
    for name in ("dev", "test"):
        info = manifest["cohorts"][name]
        assert info["n_subjects"] == len(directories[name])
        assert sum(info["class_balance"].values()) == len(directories[name])
    assert [info["n_subjects"] for info in manifest["cohorts"]["val_folds"]] == [
        len(fold) for fold in manifest["folds"]
    ]
    assert len(manifest["split_id"]) == 12
