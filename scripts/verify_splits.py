"""Audit every held-out set against the source row order and archived counts."""

from src.cohort import BASE, split_plan, study_data, splitkey, require
from pathlib import Path
import pandas as pd

expected = "97fca4e80d12a0dd693c47fef81c7bc910c69d1b8fd5f611f7c78907bd2ef86e"


def verify(membership, data, historical=True):
    plans, regenerated, counts = split_plan(data)
    pd.testing.assert_frame_equal(membership, regenerated, check_dtype=False)
    require(
        len(plans) == 15 and len(counts) == 75 and counts.overlapping_ids.eq(0).all(),
        "Partition audit failed",
    )
    pd.testing.assert_frame_equal(
        counts,
        pd.read_csv(Path(__file__).resolve().parents[1] / "docs/fold_counts.csv"),
        check_dtype=False,
    )
    if historical:
        require(
            splitkey(membership) == expected,
            "Historical split digest differs. Check the original row order and input version.",
        )
    return counts


if __name__ == "__main__":
    verify(pd.read_csv(BASE / "partitions/splits.csv"), study_data())
    print(
        "15 outer and 75 inner sets verified, zero overlaps. Historical digest matched."
    )
