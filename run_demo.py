"""CPU demonstration with invented data and the study's training functions."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from src.sample import generate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ".synthetic"
OUT.mkdir(exist_ok=True)
os.environ.update(SYNTHETIC_TEST="1", R2_WORK=str(OUT), R2_MODE="full")
from src import cohort, nested

# Small fixed examples, not selected manuscript hyperparameters.
nn = dict(batch_size=32, dropout=0.1, learning_rate=0.003, weight_decay=0.001)
ft = dict(**nn, d_model=16, n_heads=2, n_layers=1)
mlp = dict(**nn, hidden_dim=32, num_layers=2)
rf = dict(n_estimators=40, max_depth=5)
xgb = dict(n_estimators=40, max_depth=3, learning_rate=0.1)
settings = {
    "RF_balanced": rf,
    "XGB_balanced": xgb,
    "MLP": mlp,
    "FT": ft,
    "LR3": {"C": 1.0},
    "RF_mask_balanced": dict(**rf, mask_p=0.2),
    "XGB_mask_balanced": dict(**xgb, mask_p=0.2),
    "MLP_mask": dict(**mlp, mask_p=0.2),
    "RobustFT": dict(**ft, mask_p=0.2),
}


def main():
    torch.set_num_threads(2)
    nested.DEV = torch.device("cpu")
    cohort.REPEATS = 5
    cohort.EXTRA = {8}
    features, labels = generate()
    data = pd.DataFrame(features, columns=cohort.FULL)
    data["GENDER"] = np.where(data.GENDER == 0, "Female", "Male")
    data["APOE4"] = data.APOE4.astype(int)
    data["DIAGNOSIS"] = labels
    assert data.DIAGNOSIS.value_counts().to_dict() == {"CN": 100, "MCI": 100, "AD": 100}
    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    data.to_csv(examples / "synthetic.csv", index=False)
    rows = []
    for task, (neg, pos) in cohort.TASKS.items():
        d = data[data.DIAGNOSIS.isin([neg, pos])].reset_index(drop=True)
        y = d.DIAGNOSIS.eq(pos).to_numpy(np.int64)
        cv = StratifiedKFold(5, shuffle=True, random_state=17)
        for fold, (tr, te) in enumerate(cv.split(d, y), 1):
            masks = cohort.test_masks(len(te), fold)
            for name, hp in settings.items():
                pre = cohort.Preprocessor(d.iloc[tr], nested.SPECS[name][0])
                model, _ = nested.train_model(
                    name,
                    hp,
                    pre,
                    pre.apply(d.iloc[tr]),
                    y[tr],
                    nested.seed_of(task, fold) + 990,
                    refit_epochs=8,
                )
                for row in nested.evaluate(
                    model, pre, name, d.iloc[te], y[te], masks, None
                ):
                    rows.append(dict(task=task, model=name, fold=fold, **row))
        print(task, "complete", flush=True)
    scores = pd.DataFrame(rows)
    keys = ["task", "model", "condition"]
    assert len(scores) == 495 and scores.groupby(keys).fold.nunique().eq(5).all()
    result = scores.groupby(keys, sort=False)[["AUROC", "BACC", "Delta_AUROC"]].mean()
    assert np.isfinite(result.to_numpy()).all()
    result.to_csv(OUT / "metrics.csv", float_format="%.5f")
    print(result.xs("RobustFT", level="model").round(4))
    print("Synthetic only. All 99 summaries saved to", OUT / "metrics.csv")


if __name__ == "__main__":
    main()
