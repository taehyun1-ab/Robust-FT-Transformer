from src.paths import workspace, run_name, joint_archive
import zipfile
import numpy as np, pandas as pd, hashlib, json, datetime
from threadpoolctl import threadpool_limits

BOOT = 2000
SEED = 20261228
TASKS = {"AD_vs_CN": (387, 506), "AD_vs_MCI": (387, 1009), "MCI_vs_CN": (1009, 506)}
MODELS = ["RF_mask_balanced", "XGB_mask_balanced", "MLP_mask", "RobustFT"]
CONDS = ["Full", "Random1", "Random2", "Random3", "APOE4"]
MET = ["AUROC", "BACC", "SEN", "SPE", "Delta_AUROC"]


def must(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def f4(v):
    return f"{v:.4f}".replace("-0.0000", "0.0000")


def counts(y, rng):

    def one(n):
        return np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=BOOT)))

    return (one(int(sum(y))), one(int(len(y) - sum(y))))


def measures(pred, y, draw):
    pos, neg = (pred[:, y == 1], pred[:, y == 0])
    x, z = (pos[:, :, None], neg[:, None, :])
    kernel = (x > z).mean(axis=0) + 0.5 * (x == z).mean(axis=0)
    w, v = draw
    a, b = (w.shape[1], v.shape[1])
    auc = (w @ kernel * v).sum(axis=1) / (a * b)
    sen = w @ (pos >= 0.5).mean(axis=0) / a
    spe = v @ (neg < 0.5).mean(axis=0) / b
    return np.stack([auc, (sen + spe) / 2, sen, spe], axis=1)


def get_preds(folder):
    for suffix in ("basic", "joint"):
        file = folder / suffix / "outer_predictions.npz"
        meta = folder / suffix / "fold_metrics.json"
        if not (file.exists() and meta.exists()):
            continue
        info = json.loads(meta.read_text(encoding="utf-8"))
        must(
            info["sha256"] == sha(file)
            and info["fit"] == sha(folder / "final" / "fit.json"),
            "Validation failed: info['sha256'] == sha(file) and info['fit'] == sha(folder / 'final' / 'fit.json')",
        )
        with np.load(file, allow_pickle=False) as z:
            return (
                {k: z[k] for k in ["RID", "y"] + CONDS},
                {x["condition"]: x for x in info["metrics"]},
            )
    raise FileNotFoundError(
        "Check the input files, dependencies and settings for this stage."
    )


def run_check(RUN):
    data = RUN / "PRIVATE_do_not_share"
    splits = pd.read_csv(data / "splits.csv")
    summary = []
    paired = []
    errors = []
    table = []
    for ti, (task, expected) in enumerate(TASKS.items()):
        foldstats = []
        seen = set()
        positives = 0
        for f in range(1, 6):
            ids = splits.loc[
                (splits.task == task)
                & (splits.outer == f)
                & (splits.outer_role == "test"),
                "RID",
            ].to_numpy()
            must(
                len(set(ids)) == len(ids) and seen.isdisjoint(ids),
                "Validation failed: len(set(ids)) == len(ids) and seen.isdisjoint(ids)",
            )
            seen.update(ids)
            stats = {}
            for mi, m in enumerate(MODELS):
                z, orig = get_preds(data / task / f"outer_{f}" / m)
                must(
                    np.array_equal(ids, z["RID"]),
                    "Validation failed: np.array_equal(ids, z['RID'])",
                )
                if mi == 0:
                    y = z["y"]
                    positives += int(y.sum())
                    must(
                        np.array_equal(np.unique(y), [0, 1]),
                        "Validation failed: np.array_equal(np.unique(y), [0, 1])",
                    )
                    draw = counts(
                        y,
                        np.random.default_rng(np.random.SeedSequence([SEED, 8, ti, f])),
                    )
                must(
                    np.array_equal(y, z["y"]),
                    "Validation failed: np.array_equal(y, z['y'])",
                )
                for c in CONDS:
                    pred = z[c]
                    must(
                        pred.shape == (100 if c.startswith("Random") else 1, len(y))
                        and np.all((pred >= 0) & (pred <= 1)),
                        "Validation failed: pred.shape == (100 if c.startswith('Random') else 1, len(y)) and np.all((pred >= 0) & (pred <= 1))",
                    )
                    v = measures(pred, y, draw)
                    if c == "Full":
                        baseline = v[:, 0]
                    v = np.column_stack((v, baseline - v[:, 0]))
                    np.testing.assert_allclose(
                        v[0], [orig[c][k] for k in MET], rtol=0, atol=1e-10
                    )
                    stats[m, c] = v
            foldstats.append(stats)
        must(
            (positives, len(seen) - positives) == expected,
            "Validation failed: (positives, len(seen) - positives) == expected",
        )
        avg = {k: np.mean([s[k] for s in foldstats], axis=0) for k in foldstats[0]}
        for c in CONDS:
            for m in MODELS:
                v = avg[m, c]
                rec = dict(task=task, condition=c, model=m)
                for j, k in enumerate(MET):
                    rec[k] = v[0, j]
                    rec[k + "_sd"] = np.std([s[m, c][0, j] for s in foldstats], ddof=1)
                    rec[k + "_lo"], rec[k + "_hi"] = np.quantile(
                        v[1:, j], [0.025, 0.975]
                    )
                    if (
                        c != "Full"
                        and m != "RobustFT"
                        and (k in ("AUROC", "BACC", "Delta_AUROC"))
                    ):
                        diff = avg["RobustFT", c][:, j] - v[:, j]
                        low, high = np.quantile(diff[1:], [0.025, 0.975])
                        paired.append(
                            dict(
                                task=task,
                                condition=c,
                                comparison="RobustFT minus " + m,
                                metric=k,
                                difference=diff[0],
                                CI_low=low,
                                CI_high=high,
                            )
                        )
                summary.append(rec)
            if c != "Full":
                for k in ("BACC", "AUROC", "Delta_AUROC"):
                    values = [f4(avg[m, c][0, MET.index(k)]) for m in MODELS]
                    table.append(
                        dict(
                            task=task,
                            condition=c,
                            metric=k,
                            **dict(zip(MODELS, values)),
                        )
                    )
        print(task)
    must(
        len(errors) == 0 and len(paired) == 108,
        "Validation failed: len(errors) == 0 and len(paired) == 108",
    )
    return (pd.DataFrame(paired), pd.DataFrame(summary))


def make_table(left, reference, right, folds):
    pairs = ["CDRSB + MMSCORE", "MMSCORE + FAQTOTAL"]
    metrics = ["BACC", "AUROC", "Delta_AUROC"]
    names = ["vs. Random Forest", "vs. XGBoost", "vs. MLP"]
    comps = ["RobustFT minus " + m for m in MODELS[:-1]]
    df = right.loc[
        right.condition.isin(pairs)
        & right.comparison.isin(comps)
        & right.metric.isin(metrics)
    ]
    must(
        len(df) == 54 and len(left) == 108,
        "Validation failed: len(df) == 54 and len(left) == 108",
    )
    ab = pd.concat([left, df], ignore_index=True).set_index(
        ["task", "condition", "comparison", "metric"], verify_integrity=True
    )
    keys = ["task", "condition", "model"]
    source = folds.loc[folds.model.isin(MODELS)].groupby(keys)
    must(
        len(source) == 36 and source.size().eq(5).all(),
        "Validation failed: len(source) == 36 and source.size().eq(5).all()",
    )
    source = source[metrics].mean()
    check = reference.set_index(keys, verify_integrity=True)
    for t in TASKS:
        for m in MODELS:
            for k in metrics:
                np.testing.assert_allclose(
                    source.loc[(t, "Full", m), k],
                    check.loc[(t, "Full", m), k],
                    rtol=0,
                    atol=1e-10,
                )
    rows = []
    numeric = []

    def five(v):
        return f"{v:.5f}".replace("-0.00000", "0.00000").replace("-", "−")

    for t in TASKS:
        for c in CONDS[1:] + pairs:
            stats = source if c in pairs else check
            for k in metrics:
                row = {
                    "Task": t.replace("_vs_", " vs. "),
                    "Condition": c.replace("Random", "Random-"),
                    "Metric": k.replace("Delta_", "Δ"),
                }
                for m, comp, name in zip(MODELS[:-1], comps, names):
                    r = ab.loc[t, c, comp, k]
                    d, l, h = map(float, (r.difference, r.CI_low, r.CI_high))
                    must(
                        np.isfinite([d, l, h]).all() and l <= h,
                        "Validation failed: np.isfinite([d, l, h]).all() and l <= h",
                    )
                    np.testing.assert_allclose(
                        d,
                        stats.loc[(t, c, "RobustFT"), k] - stats.loc[(t, c, m), k],
                        rtol=0,
                        atol=1e-10,
                    )
                    if k == "Delta_AUROC":
                        d, l, h = (-d, -h, -l)
                    numeric.append(
                        dict(
                            task=t,
                            condition=c,
                            comparator=m,
                            metric=k,
                            difference=d,
                            CI_low=l,
                            CI_high=h,
                            direction="comparator minus RobustFT"
                            if k == "Delta_AUROC"
                            else "RobustFT minus comparator",
                        )
                    )
                    row[name] = f"{five(d)} ({five(l)}, {five(h)})"
                rows.append(row)
    must(
        len(rows) == 54 and len(numeric) == 162,
        "Validation failed: len(rows) == 54 and len(numeric) == 162",
    )
    return (pd.DataFrame(rows), pd.DataFrame(numeric))


def run_table_s8():
    RUN = workspace() / "12_nested_optuna" / run_name()
    R8 = joint_archive()
    must(
        (RUN / "PRIVATE_do_not_share" / "splits.csv").is_file(),
        "Validation failed: (RUN / 'PRIVATE_do_not_share' / 'splits.csv').is_file()",
    )
    must(R8.is_file(), "Validation failed: R8.is_file()")
    with zipfile.ZipFile(R8) as archive:
        cfg = json.loads(archive.read("Methods_and_notes.json").decode("utf-8-sig"))
        must(
            cfg["bootstrap_repetitions"] == BOOT and cfg["bootstrap_seed"] == SEED,
            "Validation failed: cfg['bootstrap_repetitions'] == BOOT and cfg['bootstrap_seed'] == SEED",
        )
        right = pd.read_csv(archive.open("R8_Paired.csv"), float_precision="round_trip")
        folds = pd.read_csv(archive.open("R8_Folds.csv"), float_precision="round_trip")
    with threadpool_limits(limits=1):
        left, ref = run_check(RUN)
        table, numeric = make_table(left, ref, right, folds)
    folder = RUN / ("Table_S8_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(exist_ok=False)
    for name, tab in [
        ("Table_S8", table),
        ("Table_S8_numeric", numeric),
        ("S7A_paired", left),
    ]:
        tab.to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig")
    print("Stage checkpoint reached.")
    print(folder / "Table_S8.csv")
    print(folder / "Table_S8_numeric.csv")
    print(table.to_string(index=False))
    return (table, numeric)


if __name__ == "__main__":
    table_s8, table_s8_numeric = run_table_s8()
