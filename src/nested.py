from src.training import aug, validation_pair
from src.artifacts import encode_json, write, read, save_csv, make_npz, checksum
from src.models import MLPClassifier, FTTransformer
from src.paths import workspace
from src.cohort import (
    require,
    study_data,
    split_plan,
    Preprocessor,
    test_masks,
    metrics,
)

BASE = workspace()
DATA = BASE / "dataframe1.csv"
RAW = BASE
OUT = BASE / "12_nested_optuna"
import os

MODE = os.environ.get("R2_MODE", "full")
EXTRA = {3, 6}
TASK_FILTER = ()
MODEL_FILTER = ()
FOLD_FILTER = ()
N_TRIALS = 15
DEVICE = "auto"
CPU_THREADS = 2
SEED = 17
VERSION = "nested_r2_01"
import json, random, time, hashlib, platform, importlib.util, zipfile
from datetime import datetime

missing_lib = [
    m
    for m in ("numpy", "pandas", "sklearn", "optuna", "xgboost", "torch", "scipy")
    if importlib.util.find_spec(m) is None
]
if missing_lib:
    raise ImportError(
        "Check the input files, dependencies and settings for this stage."
    )
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna, sklearn, xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

require(
    MODE in {"full", "check", "plan"} and EXTRA == {3, 6},
    "Validation failed: MODE in {'full', 'check', 'plan'} and EXTRA == {3, 6}",
)
require(N_TRIALS >= 3, "Validation failed: N_TRIALS >= 3")
DEV = torch.device(
    ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
)
require(
    DEV.type != "cuda" or torch.cuda.is_available(),
    "Validation failed: DEV.type != 'cuda' or torch.cuda.is_available()",
)
CHECK = MODE == "check"
OUTER = INNER = 5
TRIALS = 3 if CHECK else N_TRIALS
MAX_EPOCHS, PATIENCE = (1, 1) if CHECK else (100, 10)
REPEATS, VIEWS = (2, 2) if CHECK else (100, 16)
P_GRID = [0.1, 0.2, 0.3]
CONT = ["AGE", "CDRSB", "FAQTOTAL", "MMSCORE", "BMI", "PULSE"]
CAT = ["GENDER", "APOE4"]
FULL = CONT + CAT
COG = ["CDRSB", "FAQTOTAL", "MMSCORE"]
TASKS = {
    "AD_vs_CN": ("CN", "AD"),
    "AD_vs_MCI": ("MCI", "AD"),
    "MCI_vs_CN": ("CN", "MCI"),
}
SPECS = {
    "RF": ("RF", "none", False),
    "XGB": ("XGB", "none", False),
    "MLP": ("MLP", "none", True),
    "FT": ("FT", "none", True),
    "RobustFT": ("FT", "token", True),
    "RF_mask": ("RF", "indicator", False),
    "XGB_mask": ("XGB", "native", False),
    "MLP_mask": ("MLP", "indicator", True),
}
if 3 in EXTRA:
    SPECS["LR3"] = ("LR", "none", True)
if 6 in EXTRA:
    for name in ("RF", "XGB", "RF_mask", "XGB_mask"):
        fam, method, _ = SPECS[name]
        SPECS[name + "_balanced"] = (fam, method, True)


def filtered(xs, keep):
    require(set(keep).issubset(xs), "Validation failed: set(keep).issubset(xs)")
    return [x for x in xs if not keep or x in keep]


TASK_LIST = filtered(TASKS, TASK_FILTER)
MODEL_LIST = filtered(SPECS, MODEL_FILTER)
FOLD_LIST = filtered(range(1, OUTER + 1), FOLD_FILTER)
PARTIAL = (len(TASK_LIST), len(MODEL_LIST), len(FOLD_LIST)) != (3, len(SPECS), 5)
torch.set_num_threads(CPU_THREADS)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
optuna.logging.set_verbosity(optuna.logging.WARNING)


def seed_all(k):
    random.seed(k)
    np.random.seed(k)
    torch.manual_seed(k)
    if DEV.type == "cuda":
        torch.cuda.manual_seed_all(k)


def neural_net(pre, name, hp):
    family, method, _ = SPECS[name]
    if family == "MLP":
        return MLPClassifier(len(pre.cols) * (2 if method == "indicator" else 1), hp)
    return FTTransformer(pre, hp, method == "token")


def arrange(x, mask, pre, method):
    if method == "native":
        return np.where(mask, np.float32(np.nan), x)
    if method == "indicator":
        return np.column_stack([np.where(mask, pre.ref, x), mask.astype(np.float32)])
    if method == "none":
        require(not mask.any(), "Validation failed: not mask.any()")
    return x


def predict(model, pre, name, x, m=None):
    if m is None:
        m = np.zeros(x.shape, dtype=bool)
    require(
        m.shape == x.shape and m.dtype == bool,
        "Validation failed: m.shape == x.shape and m.dtype == bool",
    )
    neural = isinstance(model, nn.Module)
    if neural:
        model.eval()
    vals = []
    bs = 1024 if neural else 65536
    with torch.inference_mode():
        for i in range(0, len(x), bs):
            sl = slice(i, i + bs)
            z = arrange(x[sl], m[sl], pre, SPECS[name][1])
            if neural:
                logits = model(
                    torch.as_tensor(z, device=DEV), torch.as_tensor(m[sl], device=DEV)
                )
                p = logits.softmax(1)[:, 1].cpu().numpy()
            else:
                p = model.predict_proba(z)[:, 1]
            vals.append(p)
    p = np.concatenate(vals).astype(float)
    require(
        np.isfinite(p).all() and p.min() >= 0 and (p.max() <= 1),
        "Validation failed: np.isfinite(p).all() and p.min() >= 0 and (p.max() <= 1)",
    )
    return p


def train_model(name, hp, pre, x, y, seed, *, validation=None, refit_epochs=None):
    family, method, balanced = SPECS[name]
    p = hp.get("mask_p", 0.0)
    require(
        (method == "none") == (p == 0),
        "Validation failed: (method == 'none') == (p == 0)",
    )
    cw = len(y) / (2 * np.bincount(y, minlength=2)) if balanced else np.ones(2)
    if family in ("RF", "XGB", "LR"):
        config = {k: v for k, v in hp.items() if k != "mask_p"}
        if family == "RF":
            model = RandomForestClassifier(
                random_state=seed, n_jobs=CPU_THREADS, bootstrap=True, **config
            )
        elif family == "XGB":
            model = xgb.XGBClassifier(
                random_state=seed,
                n_jobs=CPU_THREADS,
                tree_method="hist",
                objective="binary:logistic",
                eval_metric="logloss",
                missing=np.nan,
                verbosity=0,
                **config,
            )
        else:
            model = LogisticRegression(
                solver="lbfgs", max_iter=3000, random_state=seed, **config
            )
        copies = VIEWS if p else 1
        a = np.vstack(
            [arrange(x, aug(seed, j, x, p), pre, method) for j in range(copies)]
        )
        model.fit(a, np.tile(y, copies), sample_weight=np.tile(cw[y], copies))
        if family == "LR":
            require(
                model.n_iter_.max() < model.max_iter,
                "Validation failed: model.n_iter_.max() < model.max_iter",
            )
        return (model, 0)
    seed_all(seed)
    model = neural_net(pre, name, hp).to(DEV)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"]
    )
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(cw, device=DEV, dtype=torch.float32)
    )
    target = torch.as_tensor(y, dtype=torch.long, device=DEV)
    if validation is None:
        require(
            refit_epochs is not None and 1 <= refit_epochs <= MAX_EPOCHS,
            "Validation failed: refit_epochs is not None and 1 <= refit_epochs <= MAX_EPOCHS",
        )
    limit = MAX_EPOCHS if validation is not None else int(refit_epochs)
    best = -np.inf
    at = 0
    for ep in range(1, limit + 1):
        model.train()
        mask = aug(seed, ep - 1, x, p)
        tx = torch.as_tensor(arrange(x, mask, pre, method), device=DEV)
        tm = torch.as_tensor(mask, device=DEV)
        order = np.random.default_rng(seed + 1000 + ep).permutation(len(y))
        bs = hp["batch_size"]
        batches = list(np.split(order, np.arange(bs, len(order), bs)))
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2:] = [np.concatenate(batches[-2:])]
        for idx in batches:
            ii = torch.as_tensor(idx, dtype=torch.long, device=DEV)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[ii], tm[ii]), target[ii])
            loss.backward()
            optimizer.step()
        if validation is not None:
            vx, vy = validation
            score = float(roc_auc_score(vy, predict(model, pre, name, vx)))
            if score > best:
                best, at = (score, ep)
                state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            if ep - at >= PATIENCE:
                break
    if validation is not None:
        model.load_state_dict(state)
        return (model, at)
    return (model, limit)


def propose(trial, name):
    fam, method, _ = SPECS[name]
    cat = trial.suggest_categorical
    fl = trial.suggest_float
    hp = {}
    if method != "none":
        hp["mask_p"] = cat("mask_p", P_GRID)
    if fam == "LR":
        hp["C"] = fl("C", 0.001, 1000.0, log=True)
    elif fam == "RF":
        hp.update(
            n_estimators=cat("n_estimators", [6, 9] if CHECK else [100, 200, 400]),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            max_features=cat("max_features", ["sqrt", "log2", 0.75, 1.0]),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        )
    elif fam == "XGB":
        hp.update(
            n_estimators=cat("n_estimators", [6, 9] if CHECK else [100, 200, 350, 500]),
            learning_rate=fl("learning_rate", 0.015, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
            colsample_bytree=fl("colsample_bytree", 0.65, 1.0),
            subsample=fl("subsample", 0.7, 1.0),
            gamma=fl("gamma", 0, 2.0),
            reg_alpha=fl("reg_alpha", 0.0001, 1.0, log=True),
            reg_lambda=fl("reg_lambda", 0.1, 20.0, log=True),
        )
    else:
        hp.update(
            batch_size=cat("batch_size", [512] if CHECK else [16, 32, 64, 128]),
            learning_rate=fl("learning_rate", 0.0001, 0.003, log=True),
            weight_decay=fl("weight_decay", 1e-05, 0.01, log=True),
            dropout=cat("dropout", [0.1, 0.2, 0.3, 0.4, 0.5]),
        )
        if fam == "MLP":
            hp.update(
                hidden_dim=cat("hidden_dim", [16, 32, 64, 128]),
                num_layers=trial.suggest_int("num_layers", 1, 3),
            )
        else:
            hp.update(
                d_model=cat("d_model", [16] if CHECK else [16, 32, 64]),
                n_heads=cat("n_heads", [2, 4]),
                n_layers=cat("n_layers", [1] if CHECK else [1, 2, 3]),
            )
    return hp


def select_inner(d, y, pairs, name, seed, directory):
    family, method, _ = SPECS[name]
    splits = []
    for j, (ia, ib) in enumerate(pairs, 1):
        a = d.iloc[ia]
        b = d.iloc[ib]
        pre = Preprocessor(a, family)
        splits.append((pre, pre.apply(a), y[ia], pre.apply(b), y[ib]))
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5),
    )
    grid = np.random.default_rng(seed + 71).permutation(P_GRID).tolist()
    if method != "none":
        study.enqueue_trial({"mask_p": grid[0]})
    rows = []

    def objective(t):
        hp = propose(t, name)
        if method != "none" and t.number == 0:
            for prob in grid[1:]:
                study.enqueue_trial({**hp, "mask_p": prob})
        scores = []
        epochs = []
        for j, (pre, xa, ya, xb, yb) in enumerate(splits, 1):
            k = seed + 73 * j
            cache = directory / "inner" / f"trial_{t.number:03d}_fold_{j}.json"
            if cache.exists():
                rec = read(cache)
                require(
                    rec["hp"] == hp and k == rec["seed"],
                    "Validation failed: rec['hp'] == hp and k == rec['seed']",
                )
            else:
                model, ep = train_model(name, hp, pre, xa, ya, k, validation=(xb, yb))
                auc, bacc = validation_pair(yb, predict(model, pre, name, xb))
                rec = dict(hp=hp, seed=k, epoch=ep, auc=auc, bacc=bacc)
                write(cache, rec)
                del model
            epochs.append(rec["epoch"])
            scores.append([rec["auc"], rec["bacc"]])
        auc, bacc = np.mean(scores, axis=0)
        rec = dict(
            trial=t.number,
            mean_val_AUROC=float(auc),
            mean_val_BACC=float(bacc),
            epochs=epochs,
            refit_epochs=int(np.median(epochs)),
            hp=hp,
            validation_AUROC=[a for a, b in scores],
            validation_BACC=[b for a, b in scores],
        )
        rows.append(rec)
        if not CHECK:
            print(
                f"  inner trial {t.number + 1:02d}/{TRIALS} | AUROC {auc:.6f} | p={hp.get('mask_p', '-')}",
                flush=True,
            )
        return float(auc)

    study.optimize(objective, n_trials=TRIALS, n_jobs=1)
    if method != "none":
        require(
            {r["hp"]["mask_p"] for r in rows} == set(P_GRID),
            "Validation failed: {r['hp']['mask_p'] for r in rows} == set(P_GRID)",
        )
    best = max(
        rows, key=lambda r: (r["mean_val_AUROC"], r["mean_val_BACC"], -r["trial"])
    )
    selection = dict(best=best, trials=rows)
    write(directory / "selection.json", selection)
    return selection


def evaluate(model, pre, name, test, y, masks, directory):
    x = pre.apply(test)
    pred = {"Full": predict(model, pre, name, x)[None, :]}
    if SPECS[name][1] != "none":
        n = len(x)
        keys = [k for k in masks if k != "Full"]
        codes = np.vstack([masks[k] for k in keys])
        ix = codes.astype(np.int64) * n + np.arange(n)
        uniq, inv = np.unique(ix.ravel(), return_inverse=True)
        m = (uniq // n)[:, None] & 1 << np.arange(8) != 0
        vals = predict(model, pre, name, x[uniq % n], m)[inv].reshape(codes.shape)
        for key, group in zip(
            keys, np.split(vals, np.cumsum([len(masks[k]) for k in keys])[:-1])
        ):
            pred[key] = group
    if directory is not None:
        make_npz(
            directory / "outer_predictions.npz", RID=test.RID.to_numpy(), y=y, **pred
        )
    rows = []
    baseline = metrics(y, pred["Full"]).AUROC.iat[0]
    for cond, p in pred.items():
        vals = metrics(y, p)
        vals["Delta_AUROC"] = baseline - vals.AUROC
        rows.append(
            dict(
                condition=cond, repetitions=len(vals), n=len(y), **vals.mean().to_dict()
            )
        )
    return rows


def freeze_final(base, name, d, y, seed, w):
    import joblib

    directory = base / "final"
    directory.mkdir(parents=True, exist_ok=True)
    pre = Preprocessor(d, SPECS[name][0])
    neural = SPECS[name][0] in {"MLP", "FT"}
    path = directory / ("weights.pt" if neural else "estimator.joblib")
    lock = directory / "fit.json"
    cfg = dict(
        name=name,
        seed=seed,
        n_train=len(d),
        trial=w["trial"],
        hp=w["hp"],
        epochs=w["refit_epochs"],
    )
    if lock.exists() and path.is_file():
        meta = read(lock)
        require(
            meta["config"] == cfg and meta["sha256"] == checksum(path),
            "Validation failed: meta['config'] == cfg and meta['sha256'] == checksum(path)",
        )
        if neural:
            model = neural_net(pre, name, w["hp"])
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            model = model.to(DEV)
        else:
            model = joblib.load(path)
        return (pre, model)
    model, ep = train_model(
        name, w["hp"], pre, pre.apply(d), y, seed, refit_epochs=w["refit_epochs"]
    )
    require(ep == w["refit_epochs"], "Validation failed: ep == w['refit_epochs']")
    p = path.with_suffix(".tmp")
    if neural:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, p)
    else:
        joblib.dump(model, p, compress=1)
    os.replace(p, path)
    joblib.dump(pre.__dict__, directory / "preprocessor.joblib", compress=1)
    write(lock, dict(config=cfg, sha256=checksum(path)))
    return (pre, model)


def seed_of(task, f):
    return SEED + 1000000 * (1 + list(TASKS).index(task)) + 10000 * f


def trial_row(task, f, name, r):
    return dict(
        task=task,
        outer=f,
        model=name,
        weighted=SPECS[name][2],
        trial=r["trial"],
        val_AUROC=r["mean_val_AUROC"],
        val_BACC=r["mean_val_BACC"],
        p=r["hp"].get("mask_p", 0.0),
        epochs=r["refit_epochs"],
        inner_best_epochs=json.dumps(r["epochs"]),
        inner_AUROC=json.dumps(r["validation_AUROC"]),
        inner_BACC=json.dumps(r["validation_BACC"]),
        params=json.dumps(r["hp"], sort_keys=True),
    )


def export_results(folder, folds, sel, trials):
    metrics_cols = [
        "AUROC",
        "BACC",
        "SEN",
        "SPE",
        "Delta_AUROC",
        "ACC",
        "F1",
        "Brier",
        "ECE",
    ]
    keys = ["task", "model", "condition"]
    require(
        not folds.duplicated(keys + ["outer"]).any(),
        "Validation failed: not folds.duplicated(keys + ['outer']).any()",
    )
    groups = folds.groupby(keys, sort=False)
    require(
        groups.size().eq(len(FOLD_LIST)).all(),
        "Validation failed: groups.size().eq(len(FOLD_LIST)).all()",
    )
    summary = groups[metrics_cols].agg(["mean", "std"])
    summary.columns = ["_".join(k) for k in summary.columns]
    summary = summary.reset_index()
    save_csv(folder / "01_inner_selected.csv", sel)
    save_csv(folder / "02_inner_trials.csv", trials)
    save_csv(folder / "03_outer_folds.csv", folds)
    save_csv(folder / "04_outer_summary.csv", summary)
    save_csv(
        folder / "05_complete.csv",
        summary[
            (summary.condition == "Full")
            & summary.model.isin(
                ["RF_balanced", "XGB_balanced", "MLP", "FT", "RobustFT", "LR3"]
            )
        ],
    )
    save_csv(
        folder / "06_masked_models.csv",
        summary[
            summary.model.isin(
                ["RF_mask_balanced", "XGB_mask_balanced", "MLP_mask", "RobustFT"]
            )
        ],
    )
    save_csv(folder / "07_p_by_fold.csv", sel[sel.p > 0])
    if 6 in EXTRA:
        matched = summary[
            summary.model.isin([n for n in MODEL_LIST if SPECS[n][2]])
        ].copy()
        save_csv(folder / "R6_all_balanced.csv", matched)
    if 8 in EXTRA:
        save_csv(
            folder / "R8_joint_masking.csv",
            summary[summary.condition.str.contains("+", regex=False)],
        )
    return summary


def nested_experiment():
    started = time.time()
    data = study_data()
    plans, membership, audit = split_plan(data)
    if MODE == "full":
        from scripts.verify_splits import verify

        verify(membership, data)
    config = dict(
        version=VERSION,
        mode=MODE,
        data_sha256=checksum(DATA),
        seed=SEED,
        trials=TRIALS,
        outer=OUTER,
        inner=INNER,
        mask_grid=P_GRID,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        repeat=REPEATS,
        views=VIEWS,
        features=FULL,
        classes=TASKS,
        rule="Inner mean complete AUROC, exact tie: higher mean validation BACC, then first trial",
        refit="Entire outer training partition, median inner best epoch. Fixed cutoff >= 0.5.",
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            xgb=xgb.__version__,
            sklearn=sklearn.__version__,
            optuna=optuna.__version__,
            pandas=pd.__version__,
            numpy=np.__version__,
        ),
        device=str(DEV),
        threads=CPU_THREADS,
    )
    tag = hashlib.sha256(encode_json(config).encode()).hexdigest()[:14]
    work = OUT / (MODE + "_" + tag)
    private = work / "PRIVATE_do_not_share"
    save_csv(private / "splits.csv", membership)
    write(private / "config.json", config)
    save_csv(work / "split_audit.csv", audit)
    print(DATA)
    print(MODE, DEV, work, flush=True)
    print("Stage checkpoint reached.")
    if MODE == "plan":
        print("Stage checkpoint reached.")
        return audit
    if CHECK:
        print("Stage checkpoint reached.")
    order = [
        (task, f, name) for task in TASK_LIST for f in FOLD_LIST for name in MODEL_LIST
    ]
    print("len(order)=", len(order), "TRIALS=", TRIALS, "INNER=", INNER)
    selected = []
    all_trials = []
    winners = {}
    for i, (task, f, name) in enumerate(order, 1):
        directory = private / task / f"outer_{f}" / name
        d, y, pairs, _, _ = plans[task, f]
        path = directory / "selection.json"
        print("Stage checkpoint reached.", flush=True)
        s = (
            read(path)
            if path.exists()
            else select_inner(d, y, pairs, name, seed_of(task, f), directory)
        )
        require(
            len(s["trials"]) == TRIALS
            and s["best"]
            == max(
                s["trials"],
                key=lambda r: (r["mean_val_AUROC"], r["mean_val_BACC"], -r["trial"]),
            ),
            "Validation failed: len(s['trials']) == TRIALS and s['best'] == max(s['trials'], key=lambda r: (r['mean_val_AUROC'], r['mean_val_BACC'], -r['trial']))",
        )
        winners[task, f, name] = s["best"]
        selected.append(trial_row(task, f, name, s["best"]))
        all_trials.extend((trial_row(task, f, name, t) for t in s["trials"]))
    selection = pd.DataFrame(selected)
    print("Stage checkpoint reached.", flush=True)
    rows = []
    oof = []
    key0 = None
    for i, (task, f, name) in enumerate(order, 1):
        d, y, pairs, test, yt = plans[task, f]
        root = private / task / f"outer_{f}"
        directory = root / name
        if key0 != (task, f):
            masks = test_masks(len(test), f)
            key0 = (task, f)
            make_npz(
                root / ("mask_codes_joint.npz" if 8 in EXTRA else "mask_codes.npz"),
                RID=test.RID.to_numpy(),
                **masks,
            )
        w = winners[task, f, name]
        pre, model = freeze_final(directory, name, d, y, seed_of(task, f) + 990, w)
        target = directory / (
            "joint" if 8 in EXTRA and SPECS[name][1] != "none" else "basic"
        )
        predpath = target / "outer_predictions.npz"
        metricpath = target / "fold_metrics.json"
        if metricpath.is_file() and predpath.is_file():
            rec = read(metricpath)
            require(
                rec["sha256"] == checksum(predpath)
                and rec["fit"] == checksum(directory / "final" / "fit.json"),
                "Validation failed: rec['sha256'] == checksum(predpath) and rec['fit'] == checksum(directory / 'final' / 'fit.json')",
            )
            pred_rows = rec["metrics"]
        else:
            pred_rows = evaluate(model, pre, name, test, yt, masks, target)
            write(
                metricpath,
                dict(
                    sha256=checksum(predpath),
                    fit=checksum(directory / "final" / "fit.json"),
                    metrics=pred_rows,
                ),
            )
        with np.load(predpath, allow_pickle=False) as z:
            require(
                np.array_equal(z["RID"], test.RID.to_numpy())
                and np.array_equal(z["y"], yt),
                "Validation failed: np.array_equal(z['RID'], test.RID.to_numpy()) and np.array_equal(z['y'], yt)",
            )
            oof.append(
                pd.DataFrame(
                    dict(
                        task=task,
                        model=name,
                        outer=f,
                        RID=z["RID"],
                        y=yt,
                        prob=z["Full"][0],
                    )
                )
            )
        rows.extend(
            (
                dict(task=task, outer=f, model=name, weighted=SPECS[name][2], **q)
                for q in pred_rows
            )
        )
        del model
        print(
            "i=",
            i,
            "len(order)=",
            len(order),
            "task=",
            task,
            "f=",
            f,
            "name=",
            name,
            "(time.time() - started) / 60=",
            (time.time() - started) / 60,
            flush=True,
        )
    oof = pd.concat(oof, ignore_index=True)
    require(
        not oof.duplicated(["task", "model", "RID"]).any(),
        "Validation failed: not oof.duplicated(['task', 'model', 'RID']).any()",
    )
    for (task, model), part in oof.groupby(["task", "model"]):
        n = sum((len(plans[task, f][4]) for f in FOLD_LIST))
        require(len(part) == n, "Validation failed: len(part) == n")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    label = ("CHECK_ONLY_" if CHECK else "") + ("SUBSET_" if PARTIAL else "") + stamp
    folder = work / ("report_" + label)
    save_csv(private / ("oof_" + label + ".csv"), oof)
    summary = export_results(
        folder, pd.DataFrame(rows), selection, pd.DataFrame(all_trials)
    )
    save_csv(folder / "08_split_audit.csv", audit)
    info = {k: v for k, v in config.items() if k != "data_sha256"}
    info.update(
        extra=sorted(EXTRA),
        models=MODEL_LIST,
        tasks=TASK_LIST,
        folds=FOLD_LIST,
        partial=PARTIAL,
        check_only=CHECK,
        model_specs={key: SPECS[key] for key in MODEL_LIST},
        random_aggregation="metric per repetition, average within fold, then mean and sample SD across folds",
        r8="CDRSB + MMSCORE and MMSCORE + FAQTOTAL. Same trained models, no refitting.",
    )
    write(folder / "analysis_settings.json", info)
    bundle = folder.with_suffix(".zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if path.suffix in {".csv", ".json"}:
                z.write(path, path.name)
    print(bundle)
    print(private)
    if CHECK or PARTIAL:
        print("Stage checkpoint reached.")
    else:
        print(
            summary.loc[
                summary.condition == "Full",
                ["task", "model", "AUROC_mean", "BACC_mean"],
            ]
            .round(4)
            .to_string(index=False)
        )
    return summary


if __name__ == "__main__":
    with threadpool_limits(limits=CPU_THREADS):
        RESULTS = nested_experiment()
