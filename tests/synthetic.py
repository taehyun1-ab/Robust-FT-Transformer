"""Exercise the frozen pipeline on generated records in a temporary directory."""

import tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


def smoke(folder):
    os.environ.update(R2_WORK=folder, R2_MODE="check")
    from src import nested as n
    from scripts.verify_splits import verify
    from src import cohort

    rng = np.random.default_rng(43)
    df = pd.DataFrame(rng.normal(size=(1902, 6)), columns=n.CONT)
    df["RID"] = np.arange(100000, 101902)
    df["DIAGNOSIS"] = rng.permutation(np.repeat(["CN", "MCI", "AD"], [506, 1009, 387]))
    df["GENDER"] = rng.choice(["Male", "Female"], len(df))
    df["APOE4"] = rng.integers(0, 3, len(df))
    df.to_csv(n.DATA, index=False)
    data = n.study_data()
    plans, membership, _ = n.split_plan(data)
    verify(membership, data, False)
    masks = n.test_masks(11, 1)
    for k in (1, 2, 3):
        a = masks[f"Random{k}"]
        assert a.shape == (100, 11) and all(int(v).bit_count() == k for v in a.flat)
    assert np.all(masks["APOE4"] == 128)
    y = np.array([0, 1, 0, 1])
    assert n.metrics(y, np.array([[0.2, 0.8, 0.5, 0.5]])).AUROC.iloc[0] == 0.875
    from src import natural

    assert len(natural.study_plan(data)[0]) == 3
    from src import statistics

    # Compare independent AUROC implementations on ties and identical resamples.
    prob = np.array([0.2, 0.8, 0.5, 0.5])
    draws = natural.boot_weights(y, np.random.default_rng(20261228))
    weights = statistics.counts(y, np.random.default_rng(20261228))
    paired = statistics.measures(prob[None, :], y, weights)
    single = natural.measures(prob, draws)
    assert paired.shape == (2001, 4)
    for j, key in enumerate(("AUROC", "BACC", "SEN", "SPE")):
        np.testing.assert_allclose(paired[:, j], single[key], atol=1e-12)
    n.TASK_LIST = ["AD_vs_CN"]
    n.FOLD_LIST = [1]
    n.MODEL_LIST = [
        "LR3",
        "RF_balanced",
        "XGB_balanced",
        "MLP",
        "FT",
        "RobustFT",
        "RF_mask_balanced",
        "XGB_mask_balanced",
        "MLP_mask",
    ]
    cohort.REPEATS = n.REPEATS
    with threadpool_limits(limits=2):
        result = n.nested_experiment()
    assert (
        set(result.model) == set(n.MODEL_LIST) and result.AUROC_mean.between(0, 1).all()
    )
    print("Synthetic smoke passed. No clinical performance claim.")


if __name__ == "__main__":
    torch.set_num_threads(2)
    os.environ["SYNTHETIC_TEST"] = "1"
    tmp = Path(__file__).resolve().parents[1] / ".synthetic"
    tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as folder:
        smoke(folder)
