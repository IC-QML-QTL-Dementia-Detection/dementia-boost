"""Integrity guard that checks the slices on disk and the folds of the manifest.

The manifest says which directory (`dev/` or `test/`) each subject's files are
in, how many files each subject has, and which subjects validate in each fold.
This module compares that record with what is actually on disk and checks that
the folds form a valid cross-validation scheme, so a stale, partial,
hand-edited, or leaky layout is refused before anything is trained on it.
"""

import os
from collections import Counter
from typing import Any

from dementia_boost.data.cohort_audit import find_shared_subjects, subject_of
from dementia_boost.data.split import DEV_DIRECTORY, DIRECTORY_NAMES
from dementia_boost.data.split_manifest import (
    MANIFEST_NAME,
    fold_split_of,
    read_manifest,
)


class SplitIntegrityError(ValueError):
    """Raised when the slices on disk or the folds do not match the manifest."""


def verify_split_layout(results_dir: str) -> dict[str, Any]:
    """Checks `dev/`, `test/`, and the folds against `split_manifest.json`.

    On disk: no subject appears in both directories; every file sits in the
    directory the manifest assigns to its subject; every subject has exactly
    the number of files the manifest records (so missing and extra files are
    both caught). In the manifest: the folds are disjoint, sit in `dev/`, and
    hold no test subject; and every fold's train, validation, and test cohorts
    hold both classes. All problems are collected and reported together, with
    the offending subject IDs.

    Args:
        results_dir: Directory holding `dev/`, `test/`, and the manifest.

    Returns:
        The manifest, so callers can read the `split_id` without a second read.

    Raises:
        FileNotFoundError: If the manifest does not exist.
        SplitIntegrityError: If any check fails.
    """
    manifest = read_manifest(os.path.join(results_dir, MANIFEST_NAME))
    expected = manifest["subjects"]
    problems = _disk_problems(results_dir, expected) + _fold_problems(manifest)

    if problems:
        raise SplitIntegrityError(
            f"The slices in {results_dir} do not match the split manifest "
            f"(split_id {manifest['split_id']}):\n- " + "\n- ".join(problems)
        )
    return manifest


def _disk_problems(results_dir: str, expected: dict[str, Any]) -> list[str]:
    """Compares the files of `dev/` and `test/` with the manifest.

    Args:
        results_dir: Directory holding `dev/` and `test/`.
        expected: The manifest's `subjects` record.

    Returns:
        One message per problem found.
    """
    problems: list[str] = []
    files_on_disk: dict[str, Counter[str]] = {}
    for directory in DIRECTORY_NAMES:
        counter: Counter[str] = Counter()
        path = os.path.join(results_dir, directory)
        names = sorted(os.listdir(path)) if os.path.isdir(path) else []
        for name in (n for n in names if n.endswith(".pt")):
            try:
                counter[subject_of(name)] += 1
            except ValueError:
                problems.append(f"unrecognised file name in {directory}: {name}")
        files_on_disk[directory] = counter

    shared = find_shared_subjects({d: set(n) for d, n in files_on_disk.items()})
    for (first, second), subjects in shared.items():
        problems.append(f"subjects in both {first} and {second}: {sorted(subjects)}")

    for directory, counter in files_on_disk.items():
        for subject in sorted(counter):
            if subject not in expected:
                problems.append(f"{subject} in {directory} is not in the manifest")
            elif expected[subject]["directory"] != directory:
                problems.append(
                    f"{subject} is in {directory} but the manifest assigns it to "
                    f"{expected[subject]['directory']}"
                )

    for subject in sorted(expected):
        directory = expected[subject]["directory"]
        found = files_on_disk.get(directory, Counter())[subject]
        if found != expected[subject]["n_files"]:
            problems.append(
                f"{subject} has {found} files in {directory}, "
                f"the manifest records {expected[subject]['n_files']}"
            )
    return problems


def _fold_problems(manifest: dict[str, Any]) -> list[str]:
    """Checks that the manifest's folds form a valid cross-validation scheme.

    Args:
        manifest: The manifest.

    Returns:
        One message per problem found.
    """
    problems: list[str] = []
    subjects = manifest["subjects"]
    seen: dict[str, int] = {}
    for index, fold in enumerate(manifest["folds"]):
        for subject in fold:
            if subject in seen:
                problems.append(
                    f"{subject} validates in folds {seen[subject]} and {index}"
                )
            seen[subject] = index
            info = subjects.get(subject)
            if info is None or info["directory"] != DEV_DIRECTORY:
                problems.append(f"{subject} of fold {index} is not a dev subject")
            elif info["fold"] != index:
                problems.append(
                    f"{subject} is listed in fold {index} but recorded in fold "
                    f"{info['fold']}"
                )
    if problems:
        return problems

    scheme = fold_split_of(manifest)
    for index in range(len(scheme.folds)):
        split = scheme.fold(index)
        for cohort, members in (
            ("train", split.train),
            ("val", split.val),
            ("test", split.test),
        ):
            classes = {subjects[s]["label"] for s in members}
            if len(classes) < 2:
                problems.append(
                    f"the {cohort} cohort of fold {index} does not hold both "
                    f"classes: {sorted(members)}"
                )
    return problems
