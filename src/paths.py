import os
from pathlib import Path


def workspace():
    base = Path(os.environ["R2_WORK"]).expanduser().resolve()
    root = Path(__file__).resolve().parents[1]
    if base.is_relative_to(root) and not (
        os.environ.get("SYNTHETIC_TEST") == "1"
        and base.is_relative_to(root / ".synthetic")
    ):
        raise ValueError("Choose a private directory outside this repository.")
    if not base.is_dir():
        raise ValueError("Create R2_WORK before running the analyses.")
    return base


def unique(folder, pattern):
    paths = list(folder.glob(pattern))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one {pattern} under {folder}. Use a clean workspace or specify an explicit input."
        )
    return paths[0]


def run_name():
    return (
        os.environ.get("R2_RUN")
        or unique(workspace() / "12_nested_optuna", "full_*").name
    )


def report():
    return (
        Path(os.environ["R2_REPORT"])
        if "R2_REPORT" in os.environ
        else unique(
            workspace() / "12_nested_optuna" / run_name(), "report_*/03_outer_folds.csv"
        ).parent
    )


def joint_archive():
    return (
        Path(os.environ["R2_JOINT"])
        if "R2_JOINT" in os.environ
        else unique(workspace() / "13_R7_R8_inference", "*/report_*.zip")
    )
