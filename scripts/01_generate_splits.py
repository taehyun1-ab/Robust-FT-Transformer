"""Save the identifier-bearing partition map only in the private workspace."""

from src.cohort import split_plan, study_data, BASE

plans, membership, counts = split_plan(study_data())
folder = BASE / "partitions"
folder.mkdir(exist_ok=True)
membership.to_csv(folder / "splits.csv", index=False)
counts.to_csv(folder / "counts.csv", index=False)
print("Private assignments generated. Run scripts/verify_splits.py next.")
