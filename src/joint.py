from src.paths import workspace, run_name

R78_BASE = workspace()
R78_RAW = R78_BASE
R78_RUN = run_name()
R78_BOOT = 2000
R78_SEED = 20261228
R78_DEVICE = "auto"
R78_EXPERIMENTS = (8,)


def evaluate_saved_r78(BASE, RAW, RUN_NAME, N_BOOT, BOOT_SEED, DEVICE, EXPERIMENTS):
    import json, zipfile, hashlib, time
    from datetime import datetime
    from contextlib import contextmanager
    import numpy as np
    import pandas as pd
    import sklearn, xgboost as xgb, joblib
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits

    started = time.monotonic()
    DATA = BASE / "dataframe1.csv"
    SOURCE = BASE / "12_nested_optuna" / RUN_NAME / "PRIVATE_do_not_share"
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
    SPECS = {
        "LR3": ("LR", "median", True),
        "RF_mask_balanced": ("RF", "indicator", True),
        "XGB_mask_balanced": ("XGB", "native", True),
        "MLP_mask": ("MLP", "indicator", True),
        "RobustFT": ("FT", "token", True),
    }
    NAMES = dict(
        zip(
            SPECS,
            [
                "LR (3 scores)",
                "Random Forest",
                "XGBoost",
                "MLP",
                "Robust FT-Transformer",
            ],
        )
    )
    JOINT = {
        "CDRSB + MMSCORE": ("CDRSB", "MMSCORE"),
        "MMSCORE + FAQTOTAL": ("MMSCORE", "FAQTOTAL"),
    }
    METRICS = ["AUROC", "BACC", "SEN", "SPE"]

    def require(ok, msg):
        if not ok:
            raise ValueError(msg)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    require(
        DEV.type in {"cpu", "cuda"}
        and (DEV.type != "cuda" or torch.cuda.is_available()),
        "Validation failed: DEV.type in {'cpu', 'cuda'} and (DEV.type != 'cuda' or torch.cuda.is_available())",
    )
    require(set(EXPERIMENTS) == {8}, "Validation failed: set(EXPERIMENTS) == {8}")
    require(
        isinstance(N_BOOT, int) and N_BOOT >= 1000,
        "Validation failed: isinstance(N_BOOT, int) and N_BOOT >= 1000",
    )
    require(SOURCE.is_dir(), "Validation failed: SOURCE.is_dir()")
    print("DEV=", DEV, "N_BOOT=", N_BOOT, "SOURCE.parent=", SOURCE.parent, flush=True)

    def checksum(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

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
            require(
                d.PTID.nunique() == 1902, "Validation failed: d.PTID.nunique() == 1902"
            )
        if "VISCODE2" in d:
            require(
                d.VISCODE2.eq("bl").all(),
                "Validation failed: d.VISCODE2.eq('bl').all()",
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
            d.APOE4.isin([0, 1, 2]).all()
            and np.isfinite(d[CONT].to_numpy(float)).all(),
            "Validation failed: d.APOE4.isin([0, 1, 2]).all() and np.isfinite(d[CONT].to_numpy(float)).all()",
        )
        return d.reset_index(drop=True)

    def split_plan(data):
        plans = {}
        private_rows = []
        audit = []
        for task, (neg, pos) in TASKS.items():
            d = data.loc[
                data.DIAGNOSIS.isin([neg, pos]), ["RID", "DIAGNOSIS"] + FULL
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
                inner = StratifiedKFold(
                    n_splits=INNER, shuffle=True, random_state=SEED + f
                )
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
        def cats(self, d):
            return np.column_stack(
                [d.GENDER.astype(str), d.APOE4.astype(int).astype(str)]
            )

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

    class MLPClassifier(nn.Module):
        def __init__(self, width, hp):
            super().__init__()
            blocks = []
            for _ in range(hp["num_layers"]):
                h = hp["hidden_dim"]
                blocks += [
                    nn.Linear(width, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(),
                    nn.Dropout(hp["dropout"]),
                ]
                width = h
            self.network = nn.Sequential(*blocks, nn.Linear(width, 2))

        def forward(self, x, mask):
            return self.network(x)

    class FTTransformer(nn.Module):
        def __init__(self, pre, hp, learned):
            super().__init__()
            d = hp["d_model"]
            self.nc = len(pre.num)
            self.cont_weight = nn.Parameter(torch.randn(self.nc, d) * 0.02)
            self.cont_bias = nn.Parameter(torch.zeros(self.nc, d))
            self.cat_embeddings = nn.ModuleList([nn.Embedding(c, d) for c in pre.cards])
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            if learned:
                self.feature_mask_token = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=hp["n_heads"],
                dim_feedforward=4 * d,
                dropout=hp["dropout"],
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=hp["n_layers"])
            self.classifier = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d),
                nn.ReLU(),
                nn.Dropout(hp["dropout"]),
                nn.Linear(d, 2),
            )

        def forward(self, x, mask):
            num = x[:, : self.nc, None] * self.cont_weight + self.cont_bias
            cats = [
                emb(x[:, self.nc + i].long())[:, None, :]
                for i, emb in enumerate(self.cat_embeddings)
            ]
            z = torch.cat([num] + cats, dim=1)
            if hasattr(self, "feature_mask_token"):
                z = torch.where(mask.unsqueeze(-1), self.feature_mask_token, z)
            seq = torch.cat([self.cls_token.expand(len(x), -1, -1), z], dim=1)
            return self.classifier(self.transformer(seq)[:, 0, :])

    def neural_net(pre, name, hp):
        family, method, _ = SPECS[name]
        if family == "MLP":
            return MLPClassifier(
                len(pre.cols) * (2 if method == "indicator" else 1), hp
            )
        return FTTransformer(pre, hp, method == "token")

    def arrange(x, mask, pre, method):
        if method == "native":
            return np.where(mask, np.float32(np.nan), x)
        if method == "indicator":
            return np.column_stack(
                [np.where(mask, pre.ref, x), mask.astype(np.float32)]
            )
        if method == "median":
            return np.where(mask, pre.ref, x)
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
                        torch.as_tensor(z, device=DEV),
                        torch.as_tensor(m[sl], device=DEV),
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

    for fpath in [SOURCE / "config.json", SOURCE / "splits.csv", DATA]:
        if not fpath.is_file():
            raise FileNotFoundError(
                "Check the input files, dependencies and settings for this stage."
            )
    cfg = read(SOURCE / "config.json")
    require(
        cfg["mode"] == "full"
        and cfg["version"] == "nested_r2_01"
        and (cfg["outer"] == cfg["inner"] == 5)
        and (cfg["trials"] == 15),
        "Validation failed: cfg['mode'] == 'full' and cfg['version'] == 'nested_r2_01' and (cfg['outer'] == cfg['inner'] == 5) and (cfg['trials'] == 15)",
    )
    require(
        cfg["features"] == FULL
        and cfg["classes"] == {k: list(v) for k, v in TASKS.items()},
        "Validation failed: cfg['features'] == FULL and cfg['classes'] == {k: list(v) for k, v in TASKS.items()}",
    )
    require(
        cfg["data_sha256"] == checksum(DATA),
        "Validation failed: cfg['data_sha256'] == checksum(DATA)",
    )
    versions = dict(
        sklearn=sklearn.__version__,
        torch=str(torch.__version__),
        xgb=xgb.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    for package, v in versions.items():
        old = cfg["versions"].get(package)
        if old and v != old:
            print("package=", package, "old=", old, "v=", v)
    OUTER = INNER = 5
    SEED = int(cfg["seed"])
    data = study_data()
    plans, reference, audit = split_plan(data)
    saved = pd.read_csv(SOURCE / "splits.csv")

    def canonical(m):
        return (
            m[reference.columns]
            .sort_values(["task", "outer", "RID"])
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(
        canonical(saved),
        canonical(reference),
        check_dtype=False,
        check_exact=True,
        obj=" nested RID ",
    )
    print("Stage checkpoint reached.", flush=True)

    def model_files(task, f, name):
        root = SOURCE / task / f"outer_{f}" / name
        folder = root / "final"
        neural = SPECS[name][0] in ("MLP", "FT")
        return [
            folder / ("weights.pt" if neural else "estimator.joblib"),
            folder / "preprocessor.joblib",
            folder / "fit.json",
            root / "selection.json",
            root / "basic" / "outer_predictions.npz",
            root / "basic" / "fold_metrics.json",
        ]

    absent = [
        p
        for t, f in plans
        for n in SPECS
        for p in model_files(t, f, n)
        if not p.is_file()
    ]
    if absent:
        raise FileNotFoundError(
            "Check the input files, dependencies and settings for this stage."
        )

    def restore(task, f, name, d, test, yt):
        path, prep, fit, sel, cache, rec = model_files(task, f, name)
        tag = f"{task} / fold {f} / {name}"
        family, method, _ = SPECS[name]
        meta = read(fit)
        winner = read(sel)["best"]
        config = meta["config"]
        seed = SEED + 1000000 * (1 + list(TASKS).index(task)) + 10000 * f + 990
        target = dict(
            name=name,
            seed=seed,
            n_train=len(d),
            trial=winner["trial"],
            hp=winner["hp"],
            epochs=winner["refit_epochs"],
        )
        require(
            config == target and checksum(path) == meta["sha256"],
            "Validation failed: config == target and checksum(path) == meta['sha256']",
        )
        metrics_record = read(rec)
        require(
            metrics_record["fit"] == checksum(fit)
            and metrics_record["sha256"] == checksum(cache),
            "Validation failed: metrics_record['fit'] == checksum(fit) and metrics_record['sha256'] == checksum(cache)",
        )
        pre = Preprocessor()
        pre.__dict__.update(joblib.load(prep))
        require(
            pre.cols == (COG if name == "LR3" else FULL),
            "Validation failed: pre.cols == (COG if name == 'LR3' else FULL)",
        )
        require(
            all((np.isclose(d[c].median(), pre.fill[c]) for c in pre.num))
            and all((d[c].mode().iloc[0] == pre.fill[c] for c in pre.cat)),
            "Validation failed: all((np.isclose(d[c].median(), pre.fill[c]) for c in pre.num)) and all((d[c].mode().iloc[0] == pre.fill[c] for c in pre.cat))",
        )
        ref = pre.apply(pd.DataFrame([pre.fill]))[0]
        require(
            np.allclose(ref, pre.ref), "Validation failed: np.allclose(ref, pre.ref)"
        )
        if family in ("MLP", "FT"):
            model = neural_net(pre, name, config["hp"])
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True), strict=True
            )
            model = model.to(DEV).eval()
        else:
            model = joblib.load(path)
            require(
                np.array_equal(model.classes_, [0, 1]),
                "Validation failed: np.array_equal(model.classes_, [0, 1])",
            )
            if family == "RF":
                model.n_jobs = 2
        with np.load(cache, allow_pickle=False) as z:
            require(
                np.array_equal(z["RID"], test.RID.to_numpy())
                and np.array_equal(z["y"], yt),
                "Validation failed: np.array_equal(z['RID'], test.RID.to_numpy()) and np.array_equal(z['y'], yt)",
            )
            original = z["Full"].reshape(-1).astype(float)
        current = predict(model, pre, name, pre.apply(test))
        require(
            current.shape == original.shape,
            "Validation failed: current.shape == original.shape",
        )
        diff = float(np.max(np.abs(current - original)))
        require(
            diff <= 2e-05 and np.array_equal(original >= 0.5, current >= 0.5),
            "Validation failed: diff <= 2e-05 and np.array_equal(original >= 0.5, current >= 0.5)",
        )
        return (pre, model, original, diff)

    def predict_frame(model, pre, name, frame, hide=()):
        raw = frame[pre.cols].copy()
        for k in hide:
            require(k in pre.cols, "Validation failed: k in pre.cols")
            raw[k] = np.nan
        x, m = pre.missing(raw)
        if hide:
            require(
                np.all(m.sum(axis=1) == len(hide)),
                "Validation failed: np.all(m.sum(axis=1) == len(hide))",
            )
        return predict(model, pre, name, x, m)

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

    def display_ci(v):
        a, b, c = interval(v)
        return f"{a:.4f} ({b:.4f} to {c:.4f})"

    def summarize(task, exp, blocks):
        r8 = exp == "R8"
        keys = (*METRICS, "Delta_AUROC") if r8 else METRICS
        count = sum((len(y) for f, y, s in blocks))
        npos = sum((int(y.sum()) for f, y, s in blocks))
        base = dict(task=task, n=count, positive=npos, negative=count - npos)
        values = {}
        for f, y, scenarios in blocks:
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [BOOT_SEED, int(exp[1]), list(TASKS).index(task), f]
                )
            )
            draws = boot_weights(y, rng)
            for name in SPECS:
                full = None
                for cond, all_preds in scenarios.items():
                    p = all_preds[name]
                    require(
                        p.shape == y.shape
                        and np.isfinite(p).all()
                        and ((p >= 0) & (p <= 1)).all(),
                        "Validation failed: p.shape == y.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()",
                    )
                    stats = measures(p, draws)
                    if r8:
                        if cond == "Full":
                            full = stats["AUROC"]
                        stats["Delta_AUROC"] = full - stats["AUROC"]
                        fold_rows.append(
                            dict(
                                task=task,
                                outer=f,
                                condition=cond,
                                model=name,
                                n=len(y),
                                positive=int(y.sum()),
                                negative=int(len(y) - y.sum()),
                                **{k: v[0] for k, v in stats.items()},
                            )
                        )
                    for k, v in stats.items():
                        values.setdefault((cond, name, k), []).append(v)
        avg = {k: np.mean(np.stack(v), axis=0) for k, v in values.items()}
        require(
            all((len(v) == len(blocks) for v in values.values())),
            "Validation failed: all((len(v) == len(blocks) for v in values.values()))",
        )
        for cond in blocks[0][2]:
            for name in SPECS:
                row = dict(**base, condition=cond, model=name)
                table = {
                    "Task": task.replace("_vs_", " vs. "),
                    "Condition": cond,
                    "N": count,
                    "Model": NAMES[name],
                }
                for k in keys:
                    if k == "Delta_AUROC" and cond == "Full":
                        table["ΔAUROC"] = "—"
                        continue
                    a = avg[cond, name, k]
                    row[k], row[k + "_lo"], row[k + "_hi"] = interval(a)
                    if r8:
                        row[k + "_sd"] = float(
                            np.std([x[0] for x in values[cond, name, k]], ddof=1)
                        )
                    table["ΔAUROC" if k == "Delta_AUROC" else k] = display_ci(a)
                    if name != "RobustFT":
                        delta = avg[cond, "RobustFT", k] - a
                        point, lo, hi = interval(delta)
                        paired[exp].append(
                            dict(
                                **base,
                                condition=cond,
                                comparison="RobustFT minus " + name,
                                metric=k,
                                difference=point,
                                CI_low=lo,
                                CI_high=hi,
                            )
                        )
                numeric[exp].append(row)
                appendix[exp].append(table)

    r8 = 8 in EXPERIMENTS
    active = ["R8"]
    label = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = BASE / "13_R7_R8_inference" / label
    priv = out / "PRIVATE_do_not_share"
    priv.mkdir(parents=True, exist_ok=False)
    report = out / ("report_" + "_".join(active) + "_" + label)
    numeric = {s: [] for s in active}
    appendix = {s: [] for s in active}
    paired = {s: [] for s in active}
    fold_rows = []
    checks = []

    def store_predictions(fname, rid, y, pred):
        arrays = {
            f"cond{j}__{name}": p
            for j, (cond, sub) in enumerate(pred.items())
            for name, p in sub.items()
        }
        np.savez_compressed(
            priv / fname,
            RID=np.asarray(rid, dtype=np.int64),
            y=y,
            conditions=np.array(list(pred)),
            **arrays,
        )

    @contextmanager
    def inference_threads():
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            with threadpool_limits(limits=2):
                yield
        finally:
            torch.set_num_threads(threads)

    with inference_threads():
        for task, (neg, pos) in TASKS.items():
            print("task=", task, flush=True)
            r8blocks = []
            for f in range(1, 6):
                d, _, _, test, yt = plans[task, f]
                predictions = {k: {} for k in ["Full", *JOINT]}
                for name in SPECS:
                    pre, model, original, diff = restore(task, f, name, d, test, yt)
                    checks.append(
                        dict(
                            task=task,
                            outer=f,
                            model=name,
                            n=len(yt),
                            max_abs_full_probability_error=diff,
                        )
                    )
                    if r8:
                        predictions["Full"][name] = original
                        for cond, hide in JOINT.items():
                            predictions[cond][name] = predict_frame(
                                model, pre, name, test, hide
                            )
                    del model, pre
                if r8:
                    store_predictions(
                        f"R8_{task}_fold{f}.npz", test.RID, yt, predictions
                    )
                    r8blocks.append((f, yt, predictions))
                print("f=", f, flush=True)
            if r8:
                summarize(task, "R8", r8blocks)
            print("N_BOOT=", N_BOOT, flush=True)
    require(len(checks) == 75, "Validation failed: len(checks) == 75")
    if r8:
        require(
            len(numeric["R8"]) == 45
            and len(fold_rows) == 225
            and (len(paired["R8"]) == 168),
            "Validation failed: len(numeric['R8']) == 45 and len(fold_rows) == 225 and (len(paired['R8']) == 168)",
        )
    report.mkdir()
    tables = {}
    notes = {}
    assumptions = f"Estimates and percentile 95% confidence intervals use {N_BOOT:,} stratified participant bootstrap resamples. The same participants were resampled across models and conditions. Intervals are conditional on the fitted models and do not include retraining or model selection variability. No multiplicity adjustment was applied. The probability threshold was 0.5. The positive class was AD for AD vs. CN and AD vs. MCI, and MCI for MCI vs. CN. AUROC, area under the receiver operating characteristic curve. BACC, balanced accuracy. SEN, sensitivity. SPE, specificity."
    models_note = "LR used only CDRSB, MMSCORE and FAQTOTAL. Each missing score was replaced by its median from the corresponding outer training set before standardization. LR was trained with complete inputs. The other four models used eight features and training-time masking. All five models used inverse-frequency class weights. The comparisons reflect differences in input sets, training and missing-data handling, as well as architecture."
    pair_note = "Differences are Robust FT-Transformer minus comparator. Positive AUROC, BACC, SEN or SPE differences favor the Robust FT-Transformer. A negative difference in ΔAUROC indicates a smaller decrease for the Robust FT-Transformer."

    def add_sheet(key, df, title, note):
        tables[key] = df
        notes[key] = dict(title=title, note=note)
        df.to_csv(report / (key + ".csv"), index=False, encoding="utf-8-sig")

    if r8:
        full8 = pd.DataFrame(appendix["R8"])
        note8 = (
            "Both listed features were masked for all participants in each held-out test fold without refitting. Estimates are unweighted means over the five outer folds. Resampling was stratified by fold and class. ΔAUROC is each model’s complete-input AUROC minus its masked-input AUROC on the same participants, computed within each fold before averaging. "
            + models_note
            + " "
            + assumptions
        )
        add_sheet(
            "R8_Table",
            full8.loc[full8.Condition.ne("Full")].reset_index(drop=True),
            "Classification performance under joint masking of cognitive and functional assessments",
            note8,
        )
        add_sheet(
            "R8_Reference",
            full8.loc[full8.Condition.eq("Full")]
            .drop(columns=["Condition", "ΔAUROC"])
            .reset_index(drop=True),
            "Complete-input references for the joint-masking analysis",
            "Each model was evaluated on its own complete inputs using the same five outer test folds. "
            + models_note
            + " "
            + assumptions,
        )
        add_sheet(
            "R8_Folds",
            pd.DataFrame(fold_rows),
            "Fold-level estimates",
            "Full denotes the saved complete-input predictions of the same fitted model. ΔAUROC is zero for Full by definition.",
        )
    for s in active:
        add_sheet(
            s + "_Paired",
            pd.DataFrame(paired[s]),
            "Paired differences in classification performance",
            pair_note + " " + assumptions,
        )
        add_sheet(
            s + "_Estimates",
            pd.DataFrame(numeric[s]),
            "Unrounded estimates and confidence limits",
            "Columns ending in _lo and _hi are 95% confidence limits. "
            + (
                "The _sd columns are sample SDs over five outer folds. "
                if s == "R8"
                else ""
            )
            + assumptions,
        )
    add_sheet(
        "Replay_check",
        pd.DataFrame(checks),
        "Complete-input prediction checks",
        "Maximum absolute difference from the saved complete-input probabilities for each fitted model on its own outer test fold.",
    )
    settings = dict(
        experiments=active,
        bootstrap_seed=BOOT_SEED,
        bootstrap_repetitions=N_BOOT,
        confidence_interval="stratified percentile 2.5% to 97.5%, conditional on frozen models",
        class_threshold=0.5,
        classes=TASKS,
        models=NAMES,
        versions=versions,
        device=str(DEV),
        joint_conditions=JOINT,
        table_notes=notes,
    )
    (report / "Methods_and_notes.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf8"
    )
    (report / "Captions_and_notes.txt").write_text(
        "\n\n".join(
            (f"[{k}] {v['title']}\nNote. {v['note']}" for k, v in notes.items())
        ),
        encoding="utf-8-sig",
    )

    def workbook(path):
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.page import PageMargins

        wb = Workbook()
        wb.remove(wb.active)
        for key, df in tables.items():
            sh = wb.create_sheet(key)
            width = len(df.columns)
            sh.sheet_view.showGridLines = False
            sh.sheet_properties.pageSetUpPr.fitToPage = True
            sh.page_setup.orientation = "landscape"
            sh.page_setup.paperSize = sh.PAPERSIZE_A4
            sh.page_setup.fitToWidth = 1
            sh.page_setup.fitToHeight = 1 if len(df) <= 30 else 0
            sh.page_margins = PageMargins(
                left=0.25, right=0.25, top=0.35, bottom=0.35, header=0.15, footer=0.15
            )
            sh.print_title_rows = "1:3"
            sh.freeze_panes = "B4"
            sh.merge_cells(start_row=1, end_row=1, start_column=1, end_column=width)
            title = sh.cell(1, 1, notes[key]["title"])
            title.font = Font(name="Calibri", size=15, bold=True, color="143451")
            title.alignment = Alignment(wrap_text=True, vertical="center")
            sh.row_dimensions[1].height = 38
            heads = list(df)
            for j, col in enumerate(heads, 1):
                cell = sh.cell(3, j, col)
                cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="135578")
                cell.alignment = Alignment(
                    horizontal="center", vertical="center", wrap_text=True
                )
                col_width = max(
                    [len(str(col)) + 3]
                    + [len(str(x)) + 3 for x in df[col] if isinstance(x, str)]
                )
                sh.column_dimensions[get_column_letter(j)].width = (
                    9 if col in ["N", "n", "outer"] else min(43, max(15, col_width))
                )
            sh.row_dimensions[3].height = 30
            for i, record in enumerate(df.itertuples(index=False, name=None), 4):
                for j, val in enumerate(record, 1):
                    c = sh.cell(i, j, None if pd.isna(val) else val)
                    c.font = Font(name="Calibri", size=11, color="16344C")
                    c.fill = PatternFill(
                        "solid", fgColor="ECF4F8" if (i - 4) // 5 % 2 == 0 else "FFFFFF"
                    )
                    if isinstance(val, float):
                        c.number_format = (
                            "0.000E+00" if key == "Replay_check" else "0.000000"
                        )
                sh.row_dimensions[i].height = 18
            last = len(df) + 3
            sh.auto_filter.ref = f"A3:{get_column_letter(width)}{last}"
            sh.merge_cells(
                start_row=last + 2, end_row=last + 2, start_column=1, end_column=width
            )
            foot = sh.cell(last + 2, 1, "Note. " + notes[key]["note"])
            foot.alignment = Alignment(wrap_text=True, vertical="top")
            foot.font = Font(name="Calibri", size=10, italic=True, color="385574")
            sh.row_dimensions[last + 2].height = (
                125 if len(notes[key]["note"]) > 550 else 58
            )
        wb.save(path)

    book = report / "R8_Supplementary.xlsx"
    try:
        workbook(book)
    except Exception as err:
        if book.exists():
            book.unlink()
        print("type(err).__name__=", type(err).__name__, "err=", err)
    bundle = report.with_suffix(".zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(report.iterdir()):
            if file.suffix in (".csv", ".txt", ".json", ".xlsx"):
                archive.write(file, arcname=file.name)
    for key in ("R8_Table",):
        if key in tables:
            print("\n" + notes[key]["title"])
            print(tables[key].to_string(index=False))
    print(
        "', '.join(active)=",
        ", ".join(active),
        "time.monotonic() - started=",
        time.monotonic() - started,
    )
    print(bundle)
    print(priv)
    return dict(tables=tables, report_dir=report, zip_path=bundle)


if __name__ == "__main__":
    R78_RESULTS = evaluate_saved_r78(
        R78_BASE, R78_RAW, R78_RUN, R78_BOOT, R78_SEED, R78_DEVICE, R78_EXPERIMENTS
    )
