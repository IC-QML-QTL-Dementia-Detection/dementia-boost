"""Read-only audit of the processed slices for patient-level leakage.

Lists the subjects of `dev/` and `test/` under `data/results` and reports every
subject that appears in both, then checks the whole layout and the folds
against the split manifest. Exits with status 1 on a leak or a mismatch, so it
can gate a pipeline. Nothing on disk is modified.
"""

import sys

from dementia_boost.data.cohort_audit import find_shared_subjects, list_cohort_subjects
from dementia_boost.data.data_loader import OasisDataLoader
from dementia_boost.data.split import DIRECTORY_NAMES
from dementia_boost.data.split_guards import SplitIntegrityError, verify_split_layout


def main() -> None:
    """Prints subjects per directory, shared subjects, and the manifest check."""
    root = OasisDataLoader.RESULTS_PATH
    directories = {
        name: list_cohort_subjects(f"{root}/{name}") for name in DIRECTORY_NAMES
    }

    for name, subjects in directories.items():
        print(f"{name}: {len(subjects)} subjects")

    shared = find_shared_subjects(directories)
    for (first, second), subjects in shared.items():
        print(f"LEAK {first} / {second}: {len(subjects)} shared: {sorted(subjects)}")

    try:
        manifest = verify_split_layout(root)
    except SplitIntegrityError as error:
        print(error)
        sys.exit(1)
    if shared:
        sys.exit(1)

    for index, fold in enumerate(manifest["folds"]):
        print(f"fold {index}: {len(fold)} validation subjects")
    print("No subject appears in both dev and test, and the folds match the manifest.")


if __name__ == "__main__":
    main()
