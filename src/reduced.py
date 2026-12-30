from src.training import aug, validation_pair
from src.artifacts import encode_json, write, read, save_csv, checksum
from src.models import MLPClassifier, FTTransformer
from src.paths import workspace, run_name, report
from src.cohort import splitkey

BASE = workspace()
DATA = BASE / "dataframe1.csv"
OUT = BASE / "15_S6_Reduced5_nested"
DEVICE = "auto"
MODE = "full"
CPU_THREADS = 2
SEED = 17
VERSION = "S6_reduced5_v1"
EXPECTED_SPLIT_HASH = "97fca4e80d12a0dd693c47fef81c7bc910c69d1b8fd5f611f7c78907bd2ef86e"
SOURCE_RUN = run_name()
import os, json, random, time, hashlib, platform, importlib.util, zipfile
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from threadpoolctl import threadpool_limits


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


require(MODE in ("full", "check"), "Validation failed: MODE in ('full', 'check')")
N_TRIALS = 15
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
VIEWS = 1
P_GRID = [0.1, 0.2, 0.3]
CONT = ["AGE", "BMI", "PULSE"]
CAT = ["GENDER", "APOE4"]
REDUCED_FEATURES = CONT + CAT
EXCLUDED = ["CDRSB", "FAQTOTAL", "MMSCORE"]
TASKS = {
    "AD_vs_CN": ("CN", "AD"),
    "AD_vs_MCI": ("MCI", "AD"),
    "MCI_vs_CN": ("CN", "MCI"),
}
SPECS = {
    "RF_balanced": ("RF", "none", True),
    "XGB_balanced": ("XGB", "none", True),
    "MLP": ("MLP", "none", True),
    "FT": ("FT", "none", True),
    "RobustFT": ("FT", "token", True),
}
NAMES = dict(
    zip(
        SPECS,
        ["Random Forest", "XGBoost", "MLP", "FT-Transformer", "Robust FT-Transformer"],
    )
)
assert len(REDUCED_FEATURES) == 5 and set(REDUCED_FEATURES).isdisjoint(EXCLUDED)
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


def study_data():
    require(DATA.is_file(), "Validation failed: DATA.is_file()")
    d = pd.read_csv(DATA, low_memory=False, encoding="utf-8-sig")
    if "GENDER" not in d and "SEX" in d:
        d = d.rename(columns={"SEX": "GENDER"})
    require(
        set(["RID", "DIAGNOSIS"] + REDUCED_FEATURES + EXCLUDED) <= set(d),
        "Validation failed: set(['RID', 'DIAGNOSIS'] + REDUCED_FEATURES + EXCLUDED) <= set(d)",
    )
    require(
        len(d) == 1902 and d.RID.is_unique and d.RID.notna().all(),
        "Validation failed: len(d) == 1902 and d.RID.is_unique and d.RID.notna().all()",
    )
    d["RID"] = pd.to_numeric(d.RID, errors="raise")
    require(
        d.RID.mod(1).eq(0).all() and d.RID.is_unique,
        "Validation failed: d.RID.mod(1).eq(0).all() and d.RID.is_unique",
    )
    d["RID"] = d.RID.astype("int64")
    if "PTID" in d:
        require(d.PTID.nunique() == 1902, "Validation failed: d.PTID.nunique() == 1902")
    if "VISCODE2" in d:
        require(
            d.VISCODE2.eq("bl").all(), "Validation failed: d.VISCODE2.eq('bl').all()"
        )
    require(
        d.DIAGNOSIS.value_counts().to_dict() == {"CN": 506, "MCI": 1009, "AD": 387},
        "Validation failed: d.DIAGNOSIS.value_counts().to_dict() == {'CN': 506, 'MCI': 1009, 'AD': 387}",
    )
    require(
        d[REDUCED_FEATURES + EXCLUDED].notna().all().all()
        and set(d.GENDER) == {"Male", "Female"},
        "Validation failed: d[REDUCED_FEATURES + EXCLUDED].notna().all().all() and set(d.GENDER) == {'Male', 'Female'}",
    )
    require(
        d.APOE4.isin([0, 1, 2]).all()
        and np.isfinite(d[CONT + EXCLUDED].to_numpy(float)).all(),
        "Validation failed: d.APOE4.isin([0, 1, 2]).all() and np.isfinite(d[CONT + EXCLUDED].to_numpy(float)).all()",
    )
    return d[["RID", "DIAGNOSIS"] + REDUCED_FEATURES].reset_index(drop=True)


def split_plan(data):
    plans = {}
    private_rows = []
    audit = []
    for task, (neg, pos) in TASKS.items():
        d = data.loc[
            data.DIAGNOSIS.isin([neg, pos]), ["RID", "DIAGNOSIS"] + REDUCED_FEATURES
        ].reset_index(drop=True)
        y = d.DIAGNOSIS.eq(pos).to_numpy(np.int64)
        rid = d.RID.to_numpy()
        outer = StratifiedKFold(n_splits=OUTER, shuffle=True, random_state=SEED)
        covered = np.zeros(len(y), int)
        for f, (dev, test) in enumerate(outer.split(d, y), 1):
            covered[test] += 1
            require(
                not set(rid[dev]) & set(rid[test]),
                "Validation failed: not set(rid[dev]) & set(rid[test])",
            )
            inner = StratifiedKFold(n_splits=INNER, shuffle=True, random_state=SEED + f)
            pairs = list(inner.split(dev, y[dev]))
            val_fold = np.zeros(len(dev), int)
            for j, (tr, va) in enumerate(pairs, 1):
                a, b, c = map(set, [rid[dev[tr]], rid[dev[va]], rid[test]])
                require(
                    not (a & b or a & c or b & c) and len(a | b | c) == len(d),
                    "Validation failed: not (a & b or a & c or b & c) and len(a | b | c) == len(d)",
                )
                require(
                    (val_fold[va] == 0).all(),
                    "Validation failed: (val_fold[va] == 0).all()",
                )
                val_fold[va] = j
                audit.append(
                    dict(
                        task=task,
                        outer=f,
                        inner=j,
                        inner_train=len(tr),
                        inner_val=len(va),
                        outer_test=len(test),
                        overlapping_ids=0,
                    )
                )
            require((val_fold > 0).all(), "Validation failed: (val_fold > 0).all()")
            mark = np.zeros(len(d), int)
            mark[dev] = val_fold
            private_rows.append(
                pd.DataFrame(
                    dict(
                        task=task,
                        RID=rid,
                        outer=f,
                        outer_role=np.where(mark == 0, "test", "development"),
                        inner_validation_fold=mark,
                    )
                )
            )
            plans[task, f] = (
                d.iloc[dev].reset_index(drop=True),
                y[dev],
                pairs,
                d.iloc[test].reset_index(drop=True),
                y[test],
            )
        require((covered == 1).all(), "Validation failed: (covered == 1).all()")
    return (plans, pd.concat(private_rows, ignore_index=True), pd.DataFrame(audit))


class Preprocessor:
    def __init__(self, d, family):
        self.num = CONT
        self.cat = CAT
        self.cols = self.num + self.cat
        self.sc = (
            StandardScaler().fit(d[self.num]) if family not in ("RF", "XGB") else None
        )
        self.enc = None
        self.cards = []
        if self.cat:
            self.enc = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).fit(self.cats(d))
            self.cards = [len(x) + 1 for x in self.enc.categories_]
        self.fill = {k: float(d[k].median()) for k in self.num}
        self.fill.update({k: d[k].mode().iloc[0] for k in self.cat})
        self.ref = self.apply(pd.DataFrame([self.fill]))[0]

    def cats(self, d):
        return np.column_stack([d.GENDER.astype(str), d.APOE4.astype(int).astype(str)])

    def apply(self, d):
        x = (
            d[self.num].to_numpy(float)
            if self.sc is None
            else self.sc.transform(d[self.num])
        )
        if self.cat:
            x = np.column_stack([x, self.enc.transform(self.cats(d)) + 1])
        require(np.isfinite(x).all(), "Validation failed: np.isfinite(x).all()")
        return x.astype(np.float32)


def neural_net(pre, name, hp):
    family, method, _ = SPECS[name]
    if family == "MLP":
        return MLPClassifier(len(pre.cols), hp)
    return FTTransformer(pre, hp, method == "token")


def arrange(x, mask, pre, method):
    require(
        x.shape[1] == 5 and pre.cols == REDUCED_FEATURES,
        "Validation failed: x.shape[1] == 5 and pre.cols == REDUCED_FEATURES",
    )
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
    if family in ("RF", "XGB"):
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
        copies = VIEWS if p else 1
        a = np.vstack(
            [arrange(x, aug(seed, j, x, p), pre, method) for j in range(copies)]
        )
        model.fit(a, np.tile(y, copies), sample_weight=np.tile(cw[y], copies))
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
    if fam == "RF":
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
                f"  trial {t.number + 1:02d}/{TRIALS} | inner AUROC {auc:.6f} | p={hp.get('mask_p', '-')}",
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


def reference_splits(membership, audit):
    require(
        splitkey(membership) == EXPECTED_SPLIT_HASH,
        "Validation failed: splitkey(membership) == EXPECTED_SPLIT_HASH",
    )
    require(
        len(audit) == 75 and audit.overlapping_ids.eq(0).all(),
        "Validation failed: len(audit) == 75 and audit.overlapping_ids.eq(0).all()",
    )
    root = BASE / "12_nested_optuna" / SOURCE_RUN / "PRIVATE_do_not_share"
    if (root / "splits.csv").is_file():
        require(
            splitkey(pd.read_csv(root / "splits.csv")) == EXPECTED_SPLIT_HASH,
            "Validation failed: splitkey(pd.read_csv(root / 'splits.csv')) == EXPECTED_SPLIT_HASH",
        )
    if (root / "config.json").is_file():
        require(
            read(root / "config.json")["data_sha256"] == checksum(DATA),
            "Validation failed: read(root / 'config.json')['data_sha256'] == checksum(DATA)",
        )


def prepare_table(reduced):
    ref = pd.read_csv(report() / "03_outer_folds.csv", float_precision="round_trip")
    ref = ref.loc[
        (ref.condition == "Full") & ref.model.isin(SPECS),
        ["task", "model", "outer", "n", "AUROC", "BACC"],
    ]
    keys = ["task", "model", "outer"]
    for x in [ref, reduced]:
        require(
            len(x) == 75 and (not x.duplicated(keys).any()),
            "Validation failed: len(x) == 75 and (not x.duplicated(keys).any())",
        )
        require(
            set(map(tuple, x[keys].values))
            == {(t, m, i) for t in TASKS for m in SPECS for i in range(1, 6)},
            "Validation failed: set(map(tuple, x[keys].values)) == {(t, m, i) for t in TASKS for m in SPECS for i in range(1, 6)}",
        )
        require(
            x[["AUROC", "BACC"]].apply(lambda c: c.between(0, 1).all()).all(),
            "Validation failed: x[['AUROC', 'BACC']].apply(lambda c: c.between(0, 1).all()).all()",
        )
    check = ref.merge(reduced, on=keys, validate="one_to_one")
    require(
        check.n_x.eq(check.n_y).all(),
        "Validation failed: check.n_x.eq(check.n_y).all()",
    )
    both = pd.concat(
        [
            ref.assign(feature_set="Full (8)"),
            reduced[ref.columns].assign(feature_set="Reduced (5)"),
        ],
        ignore_index=True,
    )
    summary = []
    for t in TASKS:
        for m in SPECS:
            for setting in ["Full (8)", "Reduced (5)"]:
                d = both[
                    (both.task == t) & (both.model == m) & (both.feature_set == setting)
                ]
                row = {
                    "Task": t.replace("_vs_", " vs. "),
                    "Model": NAMES[m],
                    "Feature set": setting,
                }
                for key in ("AUROC", "BACC"):
                    row[key + "_mean"] = d[key].mean()
                    row[key + "_sd"] = d[key].std(ddof=1)
                summary.append(row)
    raw = pd.DataFrame(summary)
    formatted = raw[["Task", "Model", "Feature set"]].copy()
    lines = [
        "**Table S6. Comparison of AUROC and BACC Before and After Excluding CDRSB, FAQTOTAL, and MMSCORE**",
        "",
        "| Task | Model | Feature set | AUROC | BACC |",
        "|---|---|---|---:|---:|",
    ]
    best = {}
    for k in ["AUROC", "BACC"]:
        av = raw[k + "_mean"].map("{:.4f}".format)
        sd = raw[k + "_sd"].map("{:.4f}".format)
        formatted[k] = av + " ± " + sd
        best[k] = av.eq(av.groupby([raw["Task"], raw["Feature set"]]).transform("max"))
    for j, row in formatted.iterrows():
        fields = [
            row["Task"] if j % 10 == 0 else "",
            row["Model"] if j % 2 == 0 else "",
            row["Feature set"],
        ]
        for k in ["AUROC", "BACC"]:
            fields.append("**" + row[k] + "**" if best[k][j] else row[k])
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "**Note.** Values are means ± sample standard deviations across the same five outer test folds of nested cross-validation. Full (8) includes all eight baseline features. Reduced (5) retains age, sex, APOE4, BMI, and seated pulse rate. Each model was tuned and refitted separately for each feature set. Bold values indicate the highest mean for each task, feature set, and metric, including ties at the reported precision.",
    ]
    return (both, raw, formatted, "\n".join(lines))


def run_S6():
    import scipy

    tic = time.time()
    data = study_data()
    plans, membership, audit = split_plan(data)
    reference_splits(membership, audit)
    cfg = dict(
        version=VERSION,
        mode=MODE,
        data_sha256=checksum(DATA),
        split_hash=EXPECTED_SPLIT_HASH,
        features=REDUCED_FEATURES,
        classes=TASKS,
        seed=SEED,
        outer=OUTER,
        inner=INNER,
        specs=SPECS,
        trials=TRIALS,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        mask_grid=P_GRID,
        selection="max mean inner AUROC, then BACC, then earliest trial; unmasked validation",
        refit="all outer development rows, median inner best epoch for neural networks",
        threshold=0.5,
        device=str(DEV),
        threads=CPU_THREADS,
        versions=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            xgboost=xgb.__version__,
            sklearn=sklearn.__version__,
            optuna=optuna.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            numpy=np.__version__,
        ),
    )
    tag = hashlib.sha256(encode_json(cfg).encode()).hexdigest()[:14]
    work = OUT / (MODE + "_" + tag)
    priv = work / "PRIVATE_do_not_share"
    save_csv(priv / "splits.csv", membership)
    write(priv / "config.json", cfg)
    print("MODE=", MODE, "DEV=", DEV, "work=", work, flush=True)
    print(REDUCED_FEATURES)
    print(75 * TRIALS * INNER, flush=True)
    cases = [(t, f, m) for t in TASKS for f in range(1, 6) for m in SPECS]
    winners = {}
    chosen = []
    trials = []
    for no, (t, f, m) in enumerate(cases, 1):
        directory = priv / t / f"outer_{f}" / m
        path = directory / "selection.json"
        d, y, pairs, _, _ = plans[t, f]
        print(
            f"[A {no}/75] {t} fold {f} {m} | {(time.time() - tic) / 60:.1f} min",
            flush=True,
        )
        sel = (
            read(path)
            if path.is_file()
            else select_inner(d, y, pairs, m, seed_of(t, f), directory)
        )
        require(
            len(sel["trials"]) == TRIALS
            and sel["best"]
            == max(
                sel["trials"],
                key=lambda r: (r["mean_val_AUROC"], r["mean_val_BACC"], -r["trial"]),
            ),
            "Validation failed: len(sel['trials']) == TRIALS and sel['best'] == max(sel['trials'], key=lambda r: (r['mean_val_AUROC'], r['mean_val_BACC'], -r['trial']))",
        )
        if m == "RobustFT":
            require(
                {u["hp"]["mask_p"] for u in sel["trials"]} == set(P_GRID),
                "Validation failed: {u['hp']['mask_p'] for u in sel['trials']} == set(P_GRID)",
            )
        w = sel["best"]
        winners[t, f, m] = w
        chosen.append(trial_row(t, f, m, w))
        trials.extend((trial_row(t, f, m, r) for r in sel["trials"]))
    print("Stage checkpoint reached.", flush=True)
    folds = []
    oof = []
    for no, (t, f, m) in enumerate(cases, 1):
        dev, y, _, test, yt = plans[t, f]
        w = winners[t, f, m]
        directory = priv / t / f"outer_{f}" / m
        pre, model = freeze_final(directory, m, dev, y, seed_of(t, f) + 990, w)
        prob = predict(model, pre, m, pre.apply(test))
        del model
        sen = float(np.mean(prob[yt == 1] >= 0.5))
        spe = float(np.mean(prob[yt == 0] < 0.5))
        folds.append(
            dict(
                task=t,
                outer=f,
                model=m,
                n=len(yt),
                AUROC=roc_auc_score(yt, prob),
                BACC=(sen + spe) / 2,
                SEN=sen,
                SPE=spe,
                weighted=True,
            )
        )
        oof.append(
            pd.DataFrame(
                dict(task=t, outer=f, model=m, RID=test.RID.to_numpy(), y=yt, prob=prob)
            )
        )
        print(
            f"[B {no}/75] {t} fold {f} {m} | {(time.time() - tic) / 60:.1f} min",
            flush=True,
        )
    pred = pd.concat(oof, ignore_index=True)
    require(
        not pred.duplicated(["task", "model", "RID"]).any()
        and len(pred) == (893 + 1396 + 1515) * 5,
        "Validation failed: not pred.duplicated(['task', 'model', 'RID']).any() and len(pred) == (893 + 1396 + 1515) * 5",
    )
    save_csv(priv / "oof_reduced5.csv", pred)
    both, raw, table, md = prepare_table(pd.DataFrame(folds))
    if CHECK:
        print("Stage checkpoint reached.")
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = work / ("report_S6_" + stamp)
    for name, df in [
        ("Table_S6", table),
        ("S6_unrounded", raw),
        ("S6_fold_metrics", both),
        ("Reduced5_selected", pd.DataFrame(chosen)),
        ("Reduced5_trials", pd.DataFrame(trials)),
        ("Reduced5_outer_folds", pd.DataFrame(folds)),
        ("split_audit", audit),
    ]:
        save_csv(folder / (name + ".csv"), df)
    (folder / "Table_S6.md").write_text(md + "\n", encoding="utf-8")
    settings = {k: v for k, v in cfg.items() if k not in ["data_sha256", "split_hash"]}
    settings["full_source"] = "03_outer_folds.csv / condition Full"
    write(folder / "settings.json", settings)
    target = folder.with_suffix(".zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for src in sorted(folder.iterdir()):
            require(
                src.suffix in [".csv", ".md", ".json"],
                "Validation failed: src.suffix in ['.csv', '.md', '.json']",
            )
            z.write(src, arcname=src.name)
    print(target, priv)
    return table


if __name__ == "__main__":
    with threadpool_limits(limits=CPU_THREADS):
        TABLE_S6 = run_S6()
