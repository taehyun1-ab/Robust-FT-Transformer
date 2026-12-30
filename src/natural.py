import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from src.training import aug, validation_pair
from src.artifacts import encode_json, write, read, save_csv, make_npz, checksum
from src.models import MLPClassifier, FTTransformer
from src.paths import workspace
from src.cohort import locate, rebuild_excluded
from pathlib import Path

BASE = workspace()
RAW = BASE
OUT = BASE / "14_R7_stratified_refit"
RUN_LABEL = "full01"
DEVICE = "auto"
CPU_THREADS = 2
SEED, BOOT_SEED = (17, 20261228)
TRIALS, N_FOLDS, N_BOOT = (15, 5, 2000)
MAX_EPOCHS, PATIENCE, VIEWS = (100, 10, 16)
P_GRID = [0.1, 0.2, 0.3]
import random, json, time, hashlib, platform, zipfile, importlib.util
import importlib.metadata as im
from datetime import datetime

packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "torch": "torch",
    "optuna": "optuna",
    "threadpoolctl": "threadpoolctl",
    "joblib": "joblib",
    "scipy": "scipy",
}
missing = [p for m, p in packages.items() if importlib.util.find_spec(m) is None]
if missing:
    raise ImportError(
        "Check the input files, dependencies and settings for this stage."
    )
import numpy as np, pandas as pd, torch, torch.nn as nn
import optuna, xgboost as xgb, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from threadpoolctl import threadpool_limits

DATA = BASE / "dataframe1.csv"
DEV = torch.device(
    ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
)
CONT = ["AGE", "CDRSB", "FAQTOTAL", "MMSCORE", "BMI", "PULSE"]
CAT = ["GENDER", "APOE4"]
FULL = CONT + CAT
COG = ["CDRSB", "FAQTOTAL", "MMSCORE"]
TASKS = {
    "AD_vs_CN": ("CN", "AD"),
    "AD_vs_MCI": ("MCI", "AD"),
    "MCI_vs_CN": ("CN", "MCI"),
}
EXPECTED = {"AD_vs_CN": (893, 60), "AD_vs_MCI": (1396, 128), "MCI_vs_CN": (1515, 140)}
SPECS = {
    "RF_mask_balanced": ("RF", "indicator"),
    "XGB_mask_balanced": ("XGB", "native"),
    "MLP_mask": ("MLP", "indicator"),
    "RobustFT": ("FT", "token"),
}
NAMES = dict(zip(SPECS, ["Random Forest", "XGBoost", "MLP", "Robust FT-Transformer"]))
METRICS = ("AUROC", "BACC", "SEN", "SPE")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


require(
    DEV.type in ("cpu", "cuda") and (DEV.type != "cuda" or torch.cuda.is_available()),
    "Validation failed: DEV.type in ('cpu', 'cuda') and (DEV.type != 'cuda' or torch.cuda.is_available())",
)
require(
    RUN_LABEL.replace("_", "").isalnum()
    and TRIALS >= 3
    and (N_FOLDS == 5)
    and (N_BOOT >= 100),
    "Validation failed: RUN_LABEL.replace('_', '').isalnum() and TRIALS >= 3 and (N_FOLDS == 5) and (N_BOOT >= 100)",
)
torch.set_num_threads(CPU_THREADS)
torch.use_deterministic_algorithms(True, warn_only=True)
if DEV.type == "cuda":
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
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
        set(["RID", "DIAGNOSIS"] + FULL) <= set(d),
        "Validation failed: set(['RID', 'DIAGNOSIS'] + FULL) <= set(d)",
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
        d[FULL].notna().all().all() and set(d.GENDER) == {"Male", "Female"},
        "Validation failed: d[FULL].notna().all().all() and set(d.GENDER) == {'Male', 'Female'}",
    )
    require(
        d.APOE4.isin([0, 1, 2]).all() and np.isfinite(d[CONT].to_numpy(float)).all(),
        "Validation failed: d.APOE4.isin([0, 1, 2]).all() and np.isfinite(d[CONT].to_numpy(float)).all()",
    )
    return d.reset_index(drop=True)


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

    def missing(self, d):
        raw = d[self.cols].copy()
        mask = raw.isna().to_numpy()
        return (self.apply(raw.fillna(self.fill)), mask)


def neural_net(pre, name, hp):
    family, method = SPECS[name]
    if family == "MLP":
        return MLPClassifier(len(pre.cols) * (2 if method == "indicator" else 1), hp)
    return FTTransformer(pre, hp, method == "token")


def arrange(x, mask, pre, method):
    if method == "native":
        return np.where(mask, np.float32(np.nan), x)
    if method == "indicator":
        return np.column_stack([np.where(mask, pre.ref, x), mask.astype(np.float32)])
    require(method == "token", "Validation failed: method == 'token'")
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
    family, method = SPECS[name]
    p = hp.get("mask_p", 0.0)
    require(p in P_GRID, "Validation failed: p in P_GRID")
    cw = len(y) / (2 * np.bincount(y, minlength=2))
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
        copies = VIEWS
        a = np.vstack(
            [arrange(x, aug(seed, j, x, p), pre, method) for j in range(copies)]
        )
        model.fit(a, np.tile(y, copies), sample_weight=np.tile(cw[y], copies))
        if family == "RF":
            model.set_params(n_jobs=1)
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
    fam, method = SPECS[name]
    cat = trial.suggest_categorical
    fl = trial.suggest_float
    hp = {}
    hp["mask_p"] = cat("mask_p", P_GRID)
    if fam == "RF":
        hp.update(
            n_estimators=cat("n_estimators", [100, 200, 400]),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            max_features=cat("max_features", ["sqrt", "log2", 0.75, 1.0]),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        )
    elif fam == "XGB":
        hp.update(
            n_estimators=cat("n_estimators", [100, 200, 350, 500]),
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
            batch_size=cat("batch_size", [16, 32, 64, 128]),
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
                d_model=cat("d_model", [16, 32, 64]),
                n_heads=cat("n_heads", [2, 4]),
                n_layers=cat("n_layers", [1, 2, 3]),
            )
    return hp


def select_cv(d, y, pairs, name, seed, directory):
    family, method = SPECS[name]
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
    study.enqueue_trial({"mask_p": grid[0]})
    rows = []

    def objective(t):
        hp = propose(t, name)
        if t.number == 0:
            for prob in grid[1:]:
                study.enqueue_trial({**hp, "mask_p": prob})
        scores = []
        epochs = []
        for j, (pre, xa, ya, xb, yb) in enumerate(splits, 1):
            k = seed + 73 * j
            cache = directory / "cv" / f"trial_{t.number:03d}_fold_{j}.json"
            if cache.exists():
                rec = read(cache)
                require(
                    rec["hp"] == hp
                    and k == rec["seed"]
                    and (rec["fold"] == j)
                    and (rec["trial"] == t.number),
                    "Validation failed: rec['hp'] == hp and k == rec['seed'] and (rec['fold'] == j) and (rec['trial'] == t.number)",
                )
            else:
                model, ep = train_model(name, hp, pre, xa, ya, k, validation=(xb, yb))
                auc, bacc = validation_pair(yb, predict(model, pre, name, xb))
                rec = dict(
                    hp=hp, seed=k, epoch=ep, auc=auc, bacc=bacc, fold=j, trial=t.number
                )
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
        print(
            f"  CV trial {t.number + 1:02d}/{TRIALS} | AUROC {auc:.6f} | BACC {bacc:.6f} | p={hp.get('mask_p', '-')}",
            flush=True,
        )
        return float(auc)

    study.optimize(objective, n_trials=TRIALS, n_jobs=1)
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


def boot_weights(y, rng):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    require(
        len(pos) * len(neg) > 0 and len(pos) + len(neg) == len(y),
        "Validation failed: len(pos) * len(neg) > 0 and len(pos) + len(neg) == len(y)",
    )

    def counts(ix):
        n = len(ix)
        return np.vstack(
            (
                np.ones(n, dtype=np.int32),
                rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(np.int32),
            )
        )

    return (pos, neg, counts(pos), counts(neg))


def measures(p, draws):
    ip, ineg, wp, wn = draws
    pp = p[ip]
    ix = np.argsort(p[ineg], kind="stable")
    pn = p[ineg[ix]]
    left = np.searchsorted(pn, pp, side="left")
    right = np.searchsorted(pn, pp, side="right")
    cs = np.zeros((len(wn), len(pn) + 1), dtype=np.int32)
    np.cumsum(wn[:, ix], axis=1, dtype=np.int32, out=cs[:, 1:])
    numer = np.sum((cs[:, left] + cs[:, right]) * wp, axis=1, dtype=np.int64)
    auc = numer / (2.0 * len(pp) * len(pn))
    sen = wp @ (pp >= 0.5).astype(np.int32) / len(pp)
    spe = wn @ (p[ineg] < 0.5).astype(np.int32) / len(pn)
    return dict(AUROC=auc, BACC=(sen + spe) / 2, SEN=sen, SPE=spe)


def interval(v):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return (float(v[0]), float(lo), float(hi))


def study_plan(d):
    plans = {}
    membership = []
    audits = []
    for i, (task, (neg, pos)) in enumerate(TASKS.items(), 1):
        dev = d.loc[
            d.DIAGNOSIS.isin([neg, pos]), ["RID", "DIAGNOSIS"] + FULL
        ].reset_index(drop=True)
        require(
            len(dev) == EXPECTED[task][0],
            "Validation failed: len(dev) == EXPECTED[task][0]",
        )
        y = dev.DIAGNOSIS.eq(pos).to_numpy(dtype=np.int64)
        ids = dev.RID.to_numpy()
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        pairs = list(splitter.split(dev, y))
        marks = np.zeros(len(y), int)
        for f, (ia, ib) in enumerate(pairs, 1):
            overlap = len(set(ids[ia]) & set(ids[ib]))
            require(
                not overlap and len(ia) + len(ib) == len(dev) and (not marks[ib].any()),
                "Validation failed: not overlap and len(ia) + len(ib) == len(dev) and (not marks[ib].any())",
            )
            marks[ib] = f
            audits.append(
                dict(
                    task=task,
                    fold=f,
                    n_train=len(ia),
                    n_val=len(ib),
                    train_positive=int(y[ia].sum()),
                    val_positive=int(y[ib].sum()),
                    overlap=overlap,
                )
            )
        require((marks > 0).all(), "Validation failed: (marks > 0).all()")
        membership.append(pd.DataFrame(dict(task=task, RID=ids, validation_fold=marks)))
        plans[task] = (dev, y, pairs, SEED + 1000000 * i)
    return (plans, pd.concat(membership, ignore_index=True), pd.DataFrame(audits))


def code_snapshot():
    return Path(__file__).read_text(encoding="utf8")


def make_run():
    src = code_snapshot()
    if not src:
        import inspect

        try:
            src = "\n".join(
                (
                    inspect.getsource(x)
                    for x in [
                        study_data,
                        study_plan,
                        Preprocessor,
                        MLPClassifier,
                        FTTransformer,
                        neural_net,
                        arrange,
                        predict,
                        aug,
                        train_model,
                        propose,
                        select_cv,
                        final_fit,
                        rebuild_excluded,
                        measures,
                        execute_section33,
                    ]
                )
            )
        except (OSError, TypeError):
            src = "r33_v1"
        print("Stage checkpoint reached.")
    versions = {}
    for k, p in packages.items():
        try:
            versions[k] = im.version(p)
        except im.PackageNotFoundError:
            versions[k] = getattr(__import__(k), "__version__", "unavailable")
    versions.update(
        python=platform.python_version(),
        torch_build=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        cpu_arch=platform.machine(),
        os=platform.system(),
    )
    if DEV.type == "cuda":
        versions["gpu"] = torch.cuda.get_device_name(DEV)
    source_hash = hashlib.sha256(src.encode()).hexdigest()
    cfg = dict(
        schema="r33_v1",
        data_sha256=checksum(DATA),
        source_sha256=source_hash,
        seed=SEED,
        bootstrap_seed=BOOT_SEED,
        cv=N_FOLDS,
        trials=TRIALS,
        bootstrap=N_BOOT,
        mask_p=P_GRID,
        views=VIEWS,
        patience=PATIENCE,
        max_epochs=MAX_EPOCHS,
        features=FULL,
        tasks=TASKS,
        models=SPECS,
        threshold=0.5,
        threads=CPU_THREADS,
        device=str(DEV),
        versions=versions,
        class_weights="n/(2*n_class) within each training partition",
        RF_prediction_threads=1,
        selection="highest mean complete validation AUROC, then BACC, then earliest trial",
        neural_refit="median best epoch for selected trial",
        bootstrap_unit="participant, stratified by class",
    )
    tag = hashlib.sha256(encode_json(cfg).encode()).hexdigest()[:14]
    run = OUT / (RUN_LABEL + "_" + tag)
    private = run / "PRIVATE_do_not_share"
    private.mkdir(parents=True, exist_ok=True)
    if (private / "config.json").exists():
        require(
            read(private / "config.json") == json.loads(encode_json(cfg)),
            "Validation failed: read(private / 'config.json') == json.loads(encode_json(cfg))",
        )
    write(private / "config.json", cfg)
    (private / "cell_snapshot.py").write_text(src, encoding="utf-8")
    env = {
        m.metadata["Name"]: m.version for m in im.distributions() if m.metadata["Name"]
    }
    write(
        private / "environment.json",
        dict(
            packages=env,
            CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        ),
    )
    return (run, private, cfg)


def final_fit(where, name, w, dev, y, seed):
    folder = where / "final"
    folder.mkdir(exist_ok=True, parents=True)
    neural = SPECS[name][0] in ("MLP", "FT")
    ck = folder / ("weights.pt" if neural else "estimator.joblib")
    pp = folder / "preprocessor.joblib"
    lock = folder / "fit.json"
    settings = dict(
        model=name,
        trial=w["trial"],
        hp=w["hp"],
        epochs=w["refit_epochs"],
        seed=seed,
        n=len(dev),
        weights=(len(y) / (2 * np.bincount(y, minlength=2))).tolist(),
        selection_sha256=checksum(where / "selection.json"),
    )
    if lock.exists():
        rec = read(lock)
        require(
            rec["settings"] == settings
            and checksum(ck) == rec["model_sha256"]
            and (checksum(pp) == rec["preprocessor_sha256"]),
            "Validation failed: rec['settings'] == settings and checksum(ck) == rec['model_sha256'] and (checksum(pp) == rec['preprocessor_sha256'])",
        )
        return "cached"
    pre = Preprocessor(dev, SPECS[name][0])
    model, used = train_model(
        name, w["hp"], pre, pre.apply(dev), y, seed, refit_epochs=w["refit_epochs"]
    )
    require(used == w["refit_epochs"], "Validation failed: used == w['refit_epochs']")
    temp = folder / "model.tmp"
    if neural:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
    else:
        joblib.dump(model, temp, compress=1)
    os.replace(temp, ck)
    joblib.dump(pre.__dict__, folder / "pre.tmp", compress=1)
    os.replace(folder / "pre.tmp", pp)
    reference = predict(model, pre, name, pre.apply(dev.iloc[:32]))
    write(
        lock,
        dict(
            settings=settings,
            model_sha256=checksum(ck),
            preprocessor_sha256=checksum(pp),
            replay=reference.tolist(),
        ),
    )
    return "new"


def load_final(where, name, dev):
    folder = where / "final"
    rec = read(folder / "fit.json")
    neural = SPECS[name][0] in ("MLP", "FT")
    ck = folder / ("weights.pt" if neural else "estimator.joblib")
    pp = folder / "preprocessor.joblib"
    require(
        rec["settings"]["model"] == name
        and checksum(ck) == rec["model_sha256"]
        and (checksum(pp) == rec["preprocessor_sha256"]),
        "Validation failed: rec['settings']['model'] == name and checksum(ck) == rec['model_sha256'] and (checksum(pp) == rec['preprocessor_sha256'])",
    )
    pre = Preprocessor.__new__(Preprocessor)
    pre.__dict__.update(joblib.load(pp))
    if neural:
        model = neural_net(pre, name, rec["settings"]["hp"])
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        model = model.to(DEV)
    else:
        model = joblib.load(ck)
    diff = float(
        np.max(
            np.abs(
                predict(model, pre, name, pre.apply(dev.iloc[:32]))
                - np.asarray(rec["replay"])
            )
        )
    )
    require(diff <= 1e-06, "Validation failed: diff <= 1e-06")
    return (pre, model, diff)


def describe_trial(task, name, w, seed, n):
    return dict(
        task=task,
        model=name,
        n_development=n,
        trial_number=w["trial"] + 1,
        trial_index=w["trial"],
        mask_p=w["hp"]["mask_p"],
        mean_val_AUROC=w["mean_val_AUROC"],
        mean_val_BACC=w["mean_val_BACC"],
        refit_epochs=w["refit_epochs"] if SPECS[name][0] in ["MLP", "FT"] else None,
        cv_best_epochs=json.dumps(w["epochs"]),
        cv_AUROC=json.dumps(w["validation_AUROC"]),
        cv_BACC=json.dumps(w["validation_BACC"]),
        sampler_seed=seed,
        refit_seed=seed + 990,
        params=json.dumps(w["hp"], sort_keys=True),
    )


def evaluate_task(task, idx, dev, e, private, rows, pairs, counts, replay):
    neg, pos = TASKS[task]
    test = e.loc[e.DIAGNOSIS.isin([neg, pos])].copy().reset_index(drop=True)
    require(
        len(test) == EXPECTED[task][1]
        and test.RID.is_unique
        and (not set(test.RID) & set(dev.RID)),
        "Validation failed: len(test) == EXPECTED[task][1] and test.RID.is_unique and (not set(test.RID) & set(dev.RID))",
    )
    y = test.DIAGNOSIS.eq(pos).to_numpy(dtype=np.int64)
    ids = test.RID.to_numpy(dtype=np.int64)
    info = dict(
        task=task, n=len(test), positive=int(y.sum()), negative=int(len(y) - y.sum())
    )
    counts.append(
        dict(
            **info,
            n_development=len(dev),
            positive_group=pos,
            negative_group=neg,
            shared_RID=0,
            height_review=int(test.height_review.sum()),
            **{k + "_missing": int(test[k].isna().sum()) for k in FULL},
        )
    )
    rng = np.random.default_rng(np.random.SeedSequence([BOOT_SEED, 7, idx, 0]))
    draws = boot_weights(y, rng)
    scenarios = {"Recorded": test}
    qc = test.copy()
    qc.loc[qc.height_review, "BMI"] = np.nan
    scenarios["BMI QC sensitivity"] = qc
    all_stats = {}
    private_preds = {"RID": ids, "y": y}
    for name in SPECS:
        pre, model, err = load_final(private / task / name, name, dev)
        replay.append(
            dict(
                task=task, model=name, n_development_checked=32, max_abs_prob_error=err
            )
        )
        for j, (case, frame) in enumerate(scenarios.items()):
            x, mask = pre.missing(frame)
            require(
                mask.any(axis=1).all() and np.array_equal(frame.RID.to_numpy(), ids),
                "Validation failed: mask.any(axis=1).all() and np.array_equal(frame.RID.to_numpy(), ids)",
            )
            prob = predict(model, pre, name, x, mask)
            private_preds[name + ("_recorded" if j == 0 else "_bmi_qc")] = prob
            stats = measures(prob, draws)
            tn, fp, fn, tp = confusion_matrix(y, prob >= 0.5, labels=[0, 1]).ravel()
            sen = tp / (tp + fn)
            spe = tn / (tn + fp)
            np.testing.assert_allclose(
                [stats[k][0] for k in METRICS],
                [roc_auc_score(y, prob), (sen + spe) / 2, sen, spe],
                atol=1e-12,
                rtol=0,
            )
            out = dict(**info, condition=case, model=name)
            for k, v in stats.items():
                out[k], out[k + "_lo"], out[k + "_hi"] = interval(v)
            rows.append(out)
            all_stats[case, name] = stats
        del model
    target = private / task / "heldout_predictions.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as old:
            require(
                set(old.files) == set(private_preds),
                "Validation failed: set(old.files) == set(private_preds)",
            )
            for key, arr in private_preds.items():
                if key in ("RID", "y"):
                    require(
                        np.array_equal(old[key], arr),
                        "Validation failed: np.array_equal(old[key], arr)",
                    )
                else:
                    np.testing.assert_allclose(old[key], arr, atol=1e-06, rtol=0)
    else:
        make_npz(target, **private_preds)
    for case in scenarios:
        for name in SPECS:
            if name == "RobustFT":
                continue
            for k in METRICS:
                v = all_stats[case, "RobustFT"][k] - all_stats[case, name][k]
                a, lo, hi = interval(v)
                pairs.append(
                    dict(
                        **info,
                        condition=case,
                        comparison="RobustFT minus " + name,
                        metric=k,
                        difference=a,
                        CI_low=lo,
                        CI_high=hi,
                    )
                )


def display_table(df):
    output = []
    for r in df.to_dict("records"):
        row = {
            "Task": r["task"].replace("_vs_", " vs. "),
            "N": r["n"],
            "Model": NAMES[r["model"]],
        }
        for k in METRICS:
            row[k] = f"{r[k]:.4f} ({r[k + '_lo']:.4f} to {r[k + '_hi']:.4f})"
        output.append(row)
    return pd.DataFrame(output)


def execute_section33():
    started = time.monotonic()
    raw_paths = {k: locate(k) for k in ("ADNIMERGE", "clinical_longitudinal_wide")}
    complete = study_data()
    plans, split_ids, audit = study_plan(complete)
    run, private, cfg = make_run()
    print("Section 3.3 |", DEV, "|", run, flush=True)
    print(len(plans) * len(SPECS) * TRIALS * N_FOLDS, flush=True)
    if (private / "splits.csv").exists():
        pd.testing.assert_frame_equal(
            pd.read_csv(private / "splits.csv"), split_ids, check_dtype=False
        )
    else:
        save_csv(private / "splits.csv", split_ids)
    winners = []
    trials = []
    jobs = []
    for task, (dev, y, folds, seed) in plans.items():
        for name in SPECS:
            where = private / task / name
            where.mkdir(exist_ok=True, parents=True)
            print(
                "len(jobs) + 1=",
                len(jobs) + 1,
                "task=",
                task,
                "name=",
                name,
                "len(dev)=",
                len(dev),
                flush=True,
            )
            selpath = where / "selection.json"
            if selpath.exists():
                selection = read(selpath)
                require(
                    len(selection["trials"]) == TRIALS
                    and {q["hp"]["mask_p"] for q in selection["trials"]} == set(P_GRID),
                    "Validation failed: len(selection['trials']) == TRIALS and {q['hp']['mask_p'] for q in selection['trials']} == set(P_GRID)",
                )
                require(
                    selection["best"]
                    == max(
                        selection["trials"],
                        key=lambda q: (
                            q["mean_val_AUROC"],
                            q["mean_val_BACC"],
                            -q["trial"],
                        ),
                    ),
                    "Validation failed: selection['best'] == max(selection['trials'], key=lambda q: (q['mean_val_AUROC'], q['mean_val_BACC'], -q['trial']))",
                )
            else:
                selection = select_cv(dev, y, folds, name, seed, where)
            best = selection["best"]
            winners.append(describe_trial(task, name, best, seed, len(dev)))
            trials.extend(
                (
                    describe_trial(task, name, w, seed, len(dev))
                    for w in selection["trials"]
                )
            )
            jobs.append((task, name, where, best))
            print(
                "best['trial'] + 1=",
                best["trial"] + 1,
                "best['hp']['mask_p']=",
                best["hp"]["mask_p"],
                "best['mean_val_AUROC']=",
                best["mean_val_AUROC"],
                flush=True,
            )
    for i, (task, name, where, best) in enumerate(jobs, 1):
        dev, y, _, seed = plans[task]
        state = final_fit(where, name, best, dev, y, seed + 990)
        print("i=", i, "task=", task, "name=", name, "state=", state, flush=True)
    record = dict(
        fits={t + "/" + n: checksum(w / "final" / "fit.json") for t, n, w, b in jobs},
        splits=checksum(private / "splits.csv"),
        raw={k: checksum(v) for k, v in raw_paths.items()},
    )
    frozen = private / "frozen_before_evaluation.json"
    if frozen.exists():
        require(read(frozen) == record, "Validation failed: read(frozen) == record")
    else:
        write(frozen, record)
    e, bmi_diff = rebuild_excluded(complete)
    save_csv(
        private / "BMI_review.csv",
        e.loc[e.height_review, ["RID", "VSHEIGHT", "VSHTUNIT", "BMI"]],
    )
    rows = []
    pairs = []
    counts = []
    replay = []
    for idx, (task, (dev, y, folds, seed)) in enumerate(plans.items()):
        print(
            "idx + 1=",
            idx + 1,
            "task=",
            task,
            "EXPECTED[task][1]=",
            EXPECTED[task][1],
            flush=True,
        )
        evaluate_task(task, idx, dev, e, private, rows, pairs, counts, replay)
    require(
        len(rows) == 24 and len(pairs) == 72 and (len(replay) == 12),
        "Validation failed: len(rows) == 24 and len(pairs) == 72 and (len(replay) == 12)",
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report = run / ("report_" + stamp)
    report.mkdir(parents=True, exist_ok=False)
    est = pd.DataFrame(rows)
    paired = pd.DataFrame(pairs)
    table = display_table(est.loc[est.condition.eq("Recorded")])
    qc = display_table(est.loc[est.condition.eq("BMI QC sensitivity")])
    outputs = {
        "01_selected_parameters": pd.DataFrame(winners),
        "02_all_trials": pd.DataFrame(trials),
        "03_CV_split_audit": audit,
        "04_test_counts": pd.DataFrame(counts),
        "05_primary_table": table,
        "06_BMI_sensitivity": qc,
        "07_estimates": est,
        "08_paired_differences": paired,
        "09_reload_check": pd.DataFrame(replay),
    }
    for name, frame in outputs.items():
        save_csv(report / (name + ".csv"), frame)
    settings = {k: v for k, v in cfg.items() if k != "data_sha256"}
    settings.update(
        names=NAMES,
        development_n=1902,
        incomplete_n=164,
        development_BMI_differences=bmi_diff,
        flag_count=int(e.height_review.sum()),
        test_role="additional internal cohort",
        paired_direction="RobustFT minus comparator",
        randomization="SeedSequence([bootstrap_seed,7,task_index,0])",
        task_order=list(TASKS),
        interval="2.5th and 97.5th percentiles, conditional on fixed fitted models",
    )
    write(report / "settings.json", settings)
    notes = "Classification performance in ADNI participants with naturally missing baseline predictors\n\nEach task used one final fit per model. Optuna selected the hyperparameters and training-time masking\nprobability using stratified five-fold cross-validation on the complete cases in that task.\nThe selected models were refitted on all eligible complete cases. All four models used inverse-frequency\nclass weights and training-time masking. The 164 participants with incomplete baseline data did not\nenter model fitting or selection. Each comparison used only the two relevant diagnostic groups.\nThe classification threshold was 0.5. Values in the primary table are estimates with 95% percentile\nconfidence intervals from stratified participant bootstrap resampling. The same resampled participants\nwere used across models. Paired differences are robust FT-Transformer minus comparator.\nIntervals are conditional on the fitted models and exclude refitting and tuning variability.\nNo multiplicity correction was applied. No complete-input reference was available in this cohort.\nThe primary analysis retained BMI as recorded. In the sensitivity analysis, BMI was treated as missing\nfor the flagged height records. The development file was unchanged.\nA bootstrap interval may collapse to a point for a perfectly classified sample. This does not imply\nthat population performance is known without uncertainty.\n"
    (report / "notes.txt").write_text(
        notes + "Bootstrap resamples: " + str(N_BOOT) + "\n", encoding="utf-8"
    )
    archive = run / ("report_S33_" + stamp + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(report.iterdir()):
            if p.name in {k + ".csv" for k in outputs} | {"settings.json", "notes.txt"}:
                z.write(p, p.name)
    print("\n", table.to_string(index=False))
    print(
        "(time.monotonic() - started) / 60=",
        (time.monotonic() - started) / 60,
        "archive=",
        archive,
    )
    print(private)
    return (outputs, archive)


if __name__ == "__main__":
    with threadpool_limits(limits=CPU_THREADS):
        S33_RESULTS, S33_ZIP = execute_section33()
