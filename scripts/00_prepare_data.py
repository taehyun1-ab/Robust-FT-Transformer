"""Rebuild eligible records and audit the original ordered development file."""

from src.cohort import (
    study_data,
    rebuild_excluded,
    FULL,
    TASKS,
    BASE,
    DATA,
    reconstruct,
)
import pandas as pd

x = reconstruct()
missing = x[FULL].isna().any(axis=1)
out = BASE / "cohort_audit"
out.mkdir(exist_ok=True)
counts = x[FULL].isna().sum()
pd.DataFrame(
    dict(observed=len(x) - counts, missing=counts, percent=100 * counts / len(x))
).to_csv(out / "S1_counts.csv")

x.loc[~missing, "DIAGNOSIS"].value_counts().to_csv(out / "T1_groups.csv")
if not DATA.exists():
    x.loc[~missing, ["PTID", "DIAGNOSIS"] + FULL].to_csv(out / "candidate_complete.csv")
    raise SystemExit(
        "Candidate only. Supply the original ordered dataframe1.csv to verify membership, values and BMI."
    )
complete = study_data()
groups = {"Overall": complete, **dict(list(complete.groupby("DIAGNOSIS")))}
summary = {}
for group, g in groups.items():
    stats = {c: f"{g[c].mean():.2f} ± {g[c].std():.2f}" for c in FULL[:6]}
    for c, levels in [("GENDER", ["Male", "Female"]), ("APOE4", [0, 1, 2])]:
        for level in levels:
            n = int(g[c].eq(level).sum())
            stats[f"{c}={level}"] = f"{n} ({100 * n / len(g):.2f}%)"
    summary[group] = stats
pd.DataFrame(summary).to_csv(out / "T2_descriptive.csv")
pd.DataFrame(
    [
        dict(
            task=t,
            negative=len(complete[complete.DIAGNOSIS == neg]),
            positive=len(complete[complete.DIAGNOSIS == pos]),
        )
        for t, (neg, pos) in TASKS.items()
    ]
).to_csv(out / "T1_tasks.csv", index=False)
excluded, diff = rebuild_excluded(complete)
print(
    "Verified counts, identifiers and non-BMI fields.",
    len(complete),
    len(excluded),
    "BMI differences above 0.01:",
    diff,
)
