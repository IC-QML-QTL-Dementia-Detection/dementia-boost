"""ETL pipeline entry-point for raw NIfTI/HDR OASIS-2 MRI volumes.

This script executes the offline ETL pipeline for 3D NIfTI/HDR brain MRI
volumes: it splits the subjects into a fixed test cohort and cross-validation
folds of the other subjects, extracts the central 2D axial slice, serializes
the test slices to `test/` and the others to `dev/` with a
`split_manifest.json` that records each subject's fold, and checks the
DataLoaders of every fold. It is safe to rerun: the `.pt` files of `dev/` and
`test/` are replaced, and the same arguments give the same split.

`--folds K` sets the number of folds (default 5). Every fold's validation
cohort needs both classes, so a small sample of subjects needs fewer folds
(the 8-subject local sample allows at most 2).
"""

import argparse
import sys

from dementia_boost.data import OasisDataLoader, OasisDataProcessor
from dementia_boost.data.split_guards import SplitIntegrityError
from dementia_boost.data.split_manifest import read_manifest
from dementia_boost.telemetry.logger import setup_logger

CSV_PATH = "./data/raw/oasis_longitudinal_demographics.csv"
SEED = 42
TEST_RATIO = 0.3
DEFAULT_N_FOLDS = 5
# Subjects with most of the images of their class, kept in train as in the paper.
MANUAL_TRAIN_IDS = ["OAS2_0001", "OAS2_0002"]
MANUAL_TEST_IDS: list[str] = []


def parse_arguments() -> argparse.Namespace:
    """Parses the command-line options.

    Returns:
        The namespace with `folds`, the number of cross-validation folds.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_N_FOLDS,
        metavar="K",
        help=f"Number of cross-validation folds (default {DEFAULT_N_FOLDS}).",
    )
    return parser.parse_args()


def main() -> None:
    """Executes the NIfTI ETL pipeline and verifies the DataLoaders of every fold."""
    arguments = parse_arguments()
    logger = setup_logger("nifti_etl_pipeline")

    logger.info("Initializing NIfTI Data Processor...")
    processor = OasisDataProcessor(csv_path=CSV_PATH)

    processor.process_and_save(
        test_ratio=TEST_RATIO,
        n_folds=arguments.folds,
        seed=SEED,
        manual_train_ids=MANUAL_TRAIN_IDS,
        manual_test_ids=MANUAL_TEST_IDS,
    )
    manifest = read_manifest(processor.manifest_path)
    logger.info(
        f"Split manifest written to {processor.manifest_path} "
        f"(split_id {manifest['split_id']}, {manifest['n_folds']} folds)"
    )
    logger.info(f"Excluded subjects: {len(processor.excluded)} (see the manifest)")

    logger.info("Checking the DataLoaders of every fold...")
    loader_manager = OasisDataLoader(batch_size=64)
    try:
        test_batches = len(loader_manager.get_data_loader("test"))
        for fold in range(manifest["n_folds"]):
            train = loader_manager.get_data_loader("train", fold)
            val = loader_manager.get_data_loader("val", fold)
            logger.info(
                f"Fold {fold}: {len(train.dataset)} train and "  # type: ignore[arg-type]
                f"{len(val.dataset)} val slices"  # type: ignore[arg-type]
            )
    except (FileNotFoundError, SplitIntegrityError) as error:
        logger.error(f"Failed to load dataset: {error}")
        sys.exit(1)
    logger.info(f"Test cohort: {test_batches} batches of 64")

    logger.info("Inspecting a sample training batch of fold 0...")
    for images, labels in loader_manager.get_data_loader("train", 0):
        logger.info(f"Images tensor shape: {images.shape}")
        logger.info(f"Images data type:    {images.dtype}")
        logger.info(f"Global Min value:    {images.min().item():.4f}")
        logger.info(f"Global Max value:    {images.max().item():.4f}")
        logger.info(f"Global Mean value:   {images.mean().item():.4f}")
        logger.info(f"Labels batch size:   {len(labels)}")
        logger.info(f"Sample Labels:       {labels}")
        break

    logger.info("NIfTI ETL pipeline execution completed successfully.")


if __name__ == "__main__":
    main()
