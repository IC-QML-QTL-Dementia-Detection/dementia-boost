"""Split manifest: the single record of the test cohort and the folds.

The manifest is written next to the processed slices. It records which
directory each subject's files are in (`dev/` or `test/`), the validation fold
of each subject, and the settings of the split. It holds no timestamps and uses
sorted keys, so running the ETL twice with the same inputs produces a
byte-identical file.
"""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

from dementia_boost.core.atomic import atomic_path
from dementia_boost.core.identity import short_hash
from dementia_boost.data.split import (
    DEV_DIRECTORY,
    TEST_DIRECTORY,
    FoldSplit,
)

MANIFEST_NAME = "split_manifest.json"


def compute_split_id(scheme: FoldSplit) -> str:
    """Hashes the test cohort and the fold assignment into a short identifier.

    Only the assignment is hashed, not the seed, the ratio, or the labels, so
    the ID changes when and only when a subject changes cohort or fold. Every
    fold of the scheme shares this ID; runs tell folds apart by their `fold`.

    Args:
        scheme: The test cohort and the folds.

    Returns:
        The short hash of the assignment (see `short_hash`).
    """
    return short_hash(
        {"test": scheme.test, "folds": scheme.folds, "train_only": scheme.train_only}
    )


def build_manifest(
    scheme: FoldSplit,
    labels: Mapping[str, int],
    file_counts: Mapping[str, int],
    excluded: Mapping[str, str],
    skipped_files: Sequence[Mapping[str, str]],
    seed: int,
    test_ratio: float,
    manual_train_ids: Sequence[str],
    manual_test_ids: Sequence[str],
) -> dict[str, Any]:
    """Assembles the manifest of one ETL run.

    Args:
        scheme: The test cohort and the folds.
        labels: Canonical subject ID to binary label, for the split subjects.
        file_counts: Canonical subject ID to the number of `.pt` files written.
        excluded: Canonical subject ID (or folder name) to the reason it was
            left out.
        skipped_files: Raw files that were not used, each with `file` and
            `reason`.
        seed: Seed given to the split.
        test_ratio: Test ratio given to the split.
        manual_train_ids: Canonical IDs forced into training.
        manual_test_ids: Canonical IDs forced into test.

    Returns:
        A JSON-serialisable dictionary. `subjects` maps each subject to its
        `directory`, its validation `fold` (`None` in test and for forced-train
        subjects), its `label`, and its `n_files`; `folds` lists each fold's
        validation subjects; `cohorts` summarises `dev`, `test`, and the
        validation cohort of each fold.
    """
    fold_of = {s: index for index, fold in enumerate(scheme.folds) for s in fold}
    directories = {DEV_DIRECTORY: scheme.dev, TEST_DIRECTORY: scheme.test}

    def summary(subjects: Sequence[str]) -> dict[str, Any]:
        return {
            "n_subjects": len(subjects),
            "n_files": sum(file_counts[s] for s in subjects),
            "class_balance": {
                str(cls): sum(1 for s in subjects if labels[s] == cls)
                for cls in sorted(set(labels.values()))
            },
        }

    return {
        "split_id": compute_split_id(scheme),
        "seed": seed,
        "test_ratio": test_ratio,
        "n_folds": len(scheme.folds),
        "manual_train_ids": list(manual_train_ids),
        "manual_test_ids": list(manual_test_ids),
        "folds": [list(fold) for fold in scheme.folds],
        "cohorts": {
            **{name: summary(subjects) for name, subjects in directories.items()},
            "val_folds": [summary(fold) for fold in scheme.folds],
        },
        "subjects": {
            subject: {
                "directory": name,
                "fold": fold_of.get(subject),
                "label": labels[subject],
                "n_files": file_counts[subject],
            }
            for name, subjects in directories.items()
            for subject in subjects
        },
        "excluded": dict(excluded),
        "skipped_files": [dict(item) for item in skipped_files],
    }


def read_manifest(path: str) -> dict[str, Any]:
    """Reads a manifest written by `write_manifest`.

    Args:
        path: Manifest file path.

    Returns:
        The manifest dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{MANIFEST_NAME} not found at {path}. "
            "Run the ETL (scripts/etl_pipeline.py) to create the cohorts."
        )
    with open(path) as handle:
        return json.load(handle)


def fold_split_of(manifest: Mapping[str, Any]) -> FoldSplit:
    """Rebuilds the test cohort and the folds a manifest records.

    Args:
        manifest: A manifest, as `build_manifest` returns it.

    Returns:
        The scheme, so `fold(i)` gives the cohorts of fold i.
    """
    subjects = manifest["subjects"]
    return FoldSplit(
        test=sorted(
            s for s, info in subjects.items() if info["directory"] == TEST_DIRECTORY
        ),
        folds=[sorted(fold) for fold in manifest["folds"]],
        train_only=sorted(
            s
            for s, info in subjects.items()
            if info["directory"] == DEV_DIRECTORY and info["fold"] is None
        ),
    )


def read_split_id(results_dir: str) -> str:
    """Reads the ID of the split that is currently on disk.

    Args:
        results_dir: Directory holding the slices and the manifest.

    Returns:
        The `split_id` recorded in the manifest.

    Raises:
        FileNotFoundError: If the manifest does not exist.
    """
    return read_manifest(os.path.join(results_dir, MANIFEST_NAME))["split_id"]


def read_n_folds(results_dir: str) -> int:
    """Reads the number of cross-validation folds of the split on disk.

    Args:
        results_dir: Directory holding the slices and the manifest.

    Returns:
        The `n_folds` recorded in the manifest.

    Raises:
        FileNotFoundError: If the manifest does not exist.
    """
    return read_manifest(os.path.join(results_dir, MANIFEST_NAME))["n_folds"]


def write_manifest(path: str, manifest: Mapping[str, Any]) -> None:
    """Writes the manifest atomically, through a temporary file.

    Args:
        path: Destination file path.
        manifest: The manifest to serialise.
    """
    with atomic_path(path) as temp_path, open(temp_path, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
