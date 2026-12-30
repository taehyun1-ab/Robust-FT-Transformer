"""Reaggregate fold metrics. No manuscript estimates are inputs."""

from src.paths import report, workspace, joint_archive
import pandas as pd
import json, zipfile

plain = ["RF_balanced", "XGB_balanced", "MLP", "FT", "RobustFT"]
masked = ["RF_mask_balanced", "XGB_mask_balanced", "MLP_mask", "RobustFT"]
metrics = ["AUROC", "BACC", "SEN", "SPE", "Delta_AUROC"]
keys = ["task", "model", "condition"]


def summarize(rows):
    if (
        rows.duplicated(keys + ["outer"]).any()
        or not rows.groupby(keys)
        .outer.apply(lambda x: set(x) == set(range(1, 6)))
        .all()
    ):
        raise ValueError("Expected five unique outer folds per group")
    stats = rows.groupby(keys)[metrics].agg(["mean", "std"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    return stats.reset_index()


def generate(folder, joint, out):
    out.mkdir(parents=True, exist_ok=True)

    def save(name, frame):
        frame.to_csv(out / (name + ".csv"), index=False)

    def read(stem):
        return pd.read_csv(folder / (stem + ".csv"), float_precision="round_trip")

    f = read("03_outer_folds")
    f = f.loc[f.weighted].copy()
    full = f[f.condition == "Full"]
    basic = f[
        f.model.isin(masked)
        & f.condition.isin(["Random1", "Random2", "Random3", "APOE4"])
    ]
    fixed = joint[joint.model.isin(masked) & (joint.condition != "Full")]
    if (len(full), len(basic), len(fixed)) != (135, 240, 120):
        raise ValueError("Incomplete weighted report or incorrect joint source")
    save("Table3", summarize(full[full.model.isin(plain)]))
    save("Table4", summarize(basic))
    save("S7", summarize(pd.concat([basic, fixed], ignore_index=True)))
    save("S4", full[full.model == "RobustFT"])
    save("S5", summarize(full[full.model == "LR3"]))
    trials = read("02_inner_trials")
    early = trials[(trials.model == "RobustFT") & (trials.trial < 3)].copy()
    if (
        len(early) != 45
        or not early.groupby(["task", "outer"])
        .p.apply(lambda p: set(p) == {0.1, 0.2, 0.3})
        .all()
    ):
        raise ValueError("Expected matched probability trials")
    s3 = early.groupby(["task", "p"])[["val_AUROC", "val_BACC"]].agg(["mean", "std"])
    s3.columns = ["_".join(k) for k in s3.columns]
    save("S3", s3.reset_index())
    selected = read("01_inner_selected")
    rows = []
    for name, g in selected[selected.model.isin(set(plain + masked))].groupby("model"):
        if len(g) != 15:
            raise ValueError(name)
        params = pd.DataFrame([json.loads(p) for p in g.params])
        if g.epochs.max() > 0:
            params["refit_epochs"] = g.epochs.to_numpy()
        for k, v in params.items():
            counts = v.value_counts()
            if k == "mask_p":
                value = ", ".join(
                    f"{p} [{counts.get(p, 0)}/15]" for p in (0.1, 0.2, 0.3)
                )
            elif k in {
                "n_estimators",
                "max_features",
                "batch_size",
                "hidden_dim",
                "dropout",
                "d_model",
                "n_heads",
                "n_layers",
            }:
                value = ", ".join(
                    f"{p} [{counts.max()}/15]"
                    for p in counts[counts == counts.max()].index
                )
            else:
                value = f"{v.median()} ({v.min()}–{v.max()})"
            rows.append(dict(model=name, parameter=k, selected=value))
    save("S2", pd.DataFrame(rows))


if __name__ == "__main__":
    with zipfile.ZipFile(joint_archive()) as z:
        joint = pd.read_csv(z.open("R8_Folds.csv"), float_precision="round_trip")
    generate(report(), joint, workspace() / "tables")
