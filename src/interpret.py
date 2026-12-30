from src.paths import workspace, run_name
from pathlib import Path

S910_BASE = workspace()
S910_RUN = run_name()
S910_DEVICE = "auto"
S910_BOOT = 2000
S910_SEED = 20261228


def run_s9_s10(BASE, RUN_NAME, DEVICE, N_BOOT, BOOT_SEED):
    import json, zipfile, hashlib, time, platform
    from datetime import datetime
    import numpy as np
    import pandas as pd
    import joblib, sklearn, torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits

    try:
        import openpyxl
        from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as ex:
        raise ImportError(
            "Check the input files, dependencies and settings for this stage."
        ) from ex
    started = time.monotonic()
    BASE = Path(BASE).expanduser()
    DATA = BASE / "dataframe1.csv"
    SOURCE = BASE / "12_nested_optuna" / RUN_NAME / "PRIVATE_do_not_share"
    DEV = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if DEVICE == "auto" else DEVICE
    )
    CONT = ["AGE", "CDRSB", "FAQTOTAL", "MMSCORE", "BMI", "PULSE"]
    CAT = ["GENDER", "APOE4"]
    FULL = CONT + CAT
    TASKS = {
        "AD_vs_CN": ("CN", "AD"),
        "AD_vs_MCI": ("MCI", "AD"),
        "MCI_vs_CN": ("CN", "MCI"),
    }
    MODEL = "RobustFT"
    MET = ["BACC", "SEN", "SPE", "AUROC"]
    OUTER = INNER = 5

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def task_label(task):
        return task.replace("_vs_", " vs. ")

    def fmt(v, n=4):
        s = f"{float(v):.{n}f}"
        return (s.lstrip("-") if float(s) == 0 else s).replace("-", "−")

    def ci_label(est, lo, hi, n=4):
        return f"{fmt(est, n)} ({fmt(lo, n)} to {fmt(hi, n)})"

    require(
        DEV.type in ("cpu", "cuda")
        and (DEV.type != "cuda" or torch.cuda.is_available()),
        "Validation failed: DEV.type in ('cpu', 'cuda') and (DEV.type != 'cuda' or torch.cuda.is_available())",
    )
    require(
        isinstance(N_BOOT, int) and N_BOOT > 0,
        "Validation failed: isinstance(N_BOOT, int) and N_BOOT > 0",
    )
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

    for p in (DATA, SOURCE / "config.json", SOURCE / "splits.csv"):
        if not p.is_file():
            raise FileNotFoundError(
                "Check the input files, dependencies and settings for this stage."
            )
    cfg = read(SOURCE / "config.json")
    require(
        cfg["mode"] == "full"
        and cfg["version"] == "nested_r2_01"
        and (cfg["outer"] == cfg["inner"] == 5),
        "Validation failed: cfg['mode'] == 'full' and cfg['version'] == 'nested_r2_01' and (cfg['outer'] == cfg['inner'] == 5)",
    )
    require(
        cfg["features"] == FULL
        and cfg["classes"] == {k: list(v) for k, v in TASKS.items()},
        "Validation failed: cfg['features'] == FULL and cfg['classes'] == {k: list(v) for k, v in TASKS.items()}",
    )
    require(
        checksum(DATA) == cfg["data_sha256"],
        "Validation failed: checksum(DATA) == cfg['data_sha256']",
    )
    SEED = int(cfg["seed"])
    versions = dict(
        torch=str(torch.__version__),
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        numpy=np.__version__,
        joblib=joblib.__version__,
        openpyxl=openpyxl.__version__,
        python=platform.python_version(),
    )
    for key, val in versions.items():
        old = cfg.get("versions", {}).get(key)
        if old and old != val:
            print("key=", key, "old=", old, "val=", val)
    data = study_data()
    plans, reference, audit = split_plan(data)
    saved = pd.read_csv(SOURCE / "splits.csv")

    def canonical(df):
        return (
            df[reference.columns]
            .sort_values(["task", "outer", "RID"])
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(
        canonical(saved),
        canonical(reference),
        check_dtype=False,
        check_exact=True,
        obj="Saved versus regenerated partitions",
    )
    print("Stage checkpoint reached.", flush=True)

    def restore(task, fold, dev, test, y):
        tag = f"{task} fold {fold}"
        root = SOURCE / task / f"outer_{fold}" / MODEL
        final = root / "final"
        folder = next(
            (
                root / k
                for k in ("basic", "joint")
                if (root / k / "outer_predictions.npz").is_file()
                and (root / k / "fold_metrics.json").is_file()
            ),
            None,
        )
        if folder is None:
            raise FileNotFoundError(
                "Check the input files, dependencies and settings for this stage."
            )
        pred_file = folder / "outer_predictions.npz"
        cached = read(folder / "fold_metrics.json")
        meta = read(final / "fit.json")
        win = read(root / "selection.json")["best"]
        fit_seed = SEED + 1000000 * (1 + list(TASKS).index(task)) + 10000 * fold + 990
        expected = dict(
            name=MODEL,
            seed=fit_seed,
            n_train=len(dev),
            trial=win["trial"],
            hp=win["hp"],
            epochs=win["refit_epochs"],
        )
        require(
            meta["config"] == expected
            and meta["sha256"] == checksum(final / "weights.pt"),
            "Validation failed: meta['config'] == expected and meta['sha256'] == checksum(final / 'weights.pt')",
        )
        require(
            cached["fit"] == checksum(final / "fit.json")
            and cached["sha256"] == checksum(pred_file),
            "Validation failed: cached['fit'] == checksum(final / 'fit.json') and cached['sha256'] == checksum(pred_file)",
        )
        with np.load(pred_file, allow_pickle=False) as z:
            require(
                np.array_equal(z["RID"], test.RID.to_numpy())
                and np.array_equal(z["y"], y),
                "Validation failed: np.array_equal(z['RID'], test.RID.to_numpy()) and np.array_equal(z['y'], y)",
            )
            full = z["Full"].astype(float).reshape(-1)
            apo = z["APOE4"].astype(float).reshape(-1)
        for p in (full, apo):
            require(
                p.shape == y.shape and ((p >= 0) & (p <= 1)).all(),
                "Validation failed: p.shape == y.shape and ((p >= 0) & (p <= 1)).all()",
            )
        pre = Preprocessor()
        pre.__dict__.update(joblib.load(final / "preprocessor.joblib"))
        require(
            pre.cols == FULL and pre.num == CONT and (pre.cat == CAT),
            "Validation failed: pre.cols == FULL and pre.num == CONT and (pre.cat == CAT)",
        )
        require(
            all((np.isclose(dev[k].median(), pre.fill[k]) for k in CONT))
            and all((dev[k].mode().iat[0] == pre.fill[k] for k in CAT)),
            "Validation failed: all((np.isclose(dev[k].median(), pre.fill[k]) for k in CONT)) and all((dev[k].mode().iat[0] == pre.fill[k] for k in CAT))",
        )
        require(
            np.allclose(pre.apply(pd.DataFrame([pre.fill]))[0], pre.ref),
            "Validation failed: np.allclose(pre.apply(pd.DataFrame([pre.fill]))[0], pre.ref)",
        )
        with torch.random.fork_rng(devices=[]):
            model = FTTransformer(pre, win["hp"], learned=True)
        model.load_state_dict(
            torch.load(final / "weights.pt", map_location="cpu", weights_only=True),
            strict=True,
        )
        return (
            model.to(DEV).eval(),
            pre.apply(test),
            full,
            apo,
            {r["condition"]: r for r in cached["metrics"]},
        )

    def predict(model, x, feature=None):
        mask = np.zeros_like(x, dtype=bool)
        if feature is not None:
            mask[:, FULL.index(feature)] = True
        with torch.inference_mode():
            logits = model(
                torch.as_tensor(x, device=DEV), torch.as_tensor(mask, device=DEV)
            )
            p = logits.softmax(dim=1)[:, 1].cpu().numpy().astype(float)
        require(
            p.shape == (len(x),) and np.isfinite(p).all(),
            "Validation failed: p.shape == (len(x),) and np.isfinite(p).all()",
        )
        return p

    def evaluate(y, p):
        sen = float((p[y == 1] >= 0.5).mean())
        spe = float((p[y == 0] < 0.5).mean())
        return dict(
            BACC=(sen + spe) / 2, SEN=sen, SPE=spe, AUROC=float(roc_auc_score(y, p))
        )

    def replay(tag, truth, current, y, rec):
        err = float(np.abs(truth - current).max())
        require(
            err <= 2e-05 and np.array_equal(truth >= 0.5, current >= 0.5),
            "Validation failed: err <= 2e-05 and np.array_equal(truth >= 0.5, current >= 0.5)",
        )
        stored = evaluate(y, truth)
        require(
            rec["n"] == len(y) and all((abs(stored[k] - rec[k]) < 1e-10 for k in MET)),
            "Validation failed: rec['n'] == len(y) and all((abs(stored[k] - rec[k]) < 1e-10 for k in MET))",
        )
        return (err, stored)

    fold_rows = []
    quality = []
    held_out = []
    with threadpool_limits(limits=2):
        for (task, fold), (dev, _, _, test, y) in plans.items():
            tag = f"{task} fold {fold}"
            model, x, full, apo, old = restore(task, fold, dev, test, y)
            e0, base = replay(tag + " Full", full, predict(model, x), y, old["Full"])
            held_out.append(
                test[["RID", "AGE", "GENDER", "APOE4", "BMI"]].assign(
                    task=task, outer=fold, y=y, prob=full
                )
            )
            for feature in FULL:
                p = predict(model, x, feature)
                if feature == "APOE4":
                    ep, scores = replay(tag + " APOE4", apo, p, y, old["APOE4"])
                    require(
                        abs(
                            base["AUROC"]
                            - scores["AUROC"]
                            - old["APOE4"]["Delta_AUROC"]
                        )
                        < 1e-10,
                        "Validation failed: abs(base['AUROC'] - scores['AUROC'] - old['APOE4']['Delta_AUROC']) < 1e-10",
                    )
                else:
                    scores = evaluate(y, p)
                fold_rows.append(
                    dict(
                        task=task,
                        outer=fold,
                        feature="SEX" if feature == "GENDER" else feature,
                        n=len(y),
                        **scores,
                        complete_AUROC=base["AUROC"],
                        Delta_AUROC=base["AUROC"] - scores["AUROC"],
                    )
                )
            quality.append(
                dict(
                    task=task,
                    outer=fold,
                    n=len(y),
                    full_max_error=e0,
                    APOE4_max_error=ep,
                )
            )
            del model
            print("len(quality)=", len(quality), "tag=", tag, flush=True)
    folds = pd.DataFrame(fold_rows)
    oof = pd.concat(held_out, ignore_index=True)
    require(
        len(folds) == 120
        and (not folds.duplicated(["task", "outer", "feature"]).any()),
        "Validation failed: len(folds) == 120 and (not folds.duplicated(['task', 'outer', 'feature']).any())",
    )
    require(
        len(oof) == 3804 and (not oof.duplicated(["task", "RID"]).any()),
        "Validation failed: len(oof) == 3804 and (not oof.duplicated(['task', 'RID']).any())",
    )
    for combined in sorted(SOURCE.glob("oof_[0-9]*.csv")):
        combined_frame = pd.read_csv(combined, float_precision="round_trip")
        if not combined_frame.model.eq(MODEL).any():
            continue
        original = combined_frame.loc[combined_frame.model.eq(MODEL)]

        def order(df):
            return (
                df[["task", "outer", "RID", "y", "prob"]]
                .sort_values(["task", "outer", "RID"])
                .reset_index(drop=True)
            )

        pd.testing.assert_frame_equal(
            order(original),
            order(oof),
            check_dtype=False,
            rtol=0,
            atol=1e-10,
            obj=" OOF CSV",
        )
        print("combined.name=", combined.name, flush=True)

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

    def bootstrap_auc(p, draws):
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
        return auc

    def interval(v):
        lo, hi = np.quantile(v[1:], [0.025, 0.975])
        return (float(v[0]), float(lo), float(hi))

    s9rows = []
    raw9 = []
    for (task, feature), group in folds.groupby(["task", "feature"], sort=False):
        require(
            set(group.outer) == set(range(1, 6)) and len(group) == 5,
            "Validation failed: set(group.outer) == set(range(1, 6)) and len(group) == 5",
        )
        record = {"Task": task_label(task), "Masked Feature": feature}
        numeric = dict(
            task=task, feature=feature, complete_AUROC_mean=group.complete_AUROC.mean()
        )
        for key in MET:
            avg, sd = (group[key].mean(), group[key].std(ddof=1))
            record[key] = f"{fmt(avg)} ± {fmt(sd)}"
            numeric[key + "_mean"] = avg
            numeric[key + "_SD"] = sd
        delta = group.Delta_AUROC.mean()
        require(
            abs(delta - (numeric["complete_AUROC_mean"] - numeric["AUROC_mean"]))
            < 1e-12,
            "Validation failed: abs(delta - (numeric['complete_AUROC_mean'] - numeric['AUROC_mean'])) < 1e-12",
        )
        record["ΔAUROC"] = fmt(delta)
        numeric["Delta_AUROC_mean"] = delta
        s9rows.append(record)
        raw9.append(numeric)
    s9 = pd.DataFrame(s9rows)
    num9 = pd.DataFrame(raw9)
    largest = num9.groupby("task", sort=False).Delta_AUROC_mean.transform("max")
    top_idx = set(num9.index[num9.Delta_AUROC_mean.eq(largest)])
    top3 = []
    for task, group in num9.groupby("task", sort=False):
        for j, row in enumerate(group.nlargest(3, "Delta_AUROC_mean").itertuples(), 1):
            top3.append(
                {
                    "Task": task_label(task),
                    "Rank": j,
                    "Masked Feature": row.feature,
                    "Complete AUROC": fmt(row.complete_AUROC_mean),
                    "Masked AUROC": fmt(row.AUROC_mean),
                    "ΔAUROC": fmt(row.Delta_AUROC_mean),
                }
            )
    top3 = pd.DataFrame(top3)
    s10rows = []
    raw10 = []
    diffrows = []
    rawdiff = []
    for ti, task in enumerate(TASKS):
        d = oof.loc[oof.task.eq(task)].sort_values("RID").reset_index(drop=True)
        subgroups = [
            ("Age", "Age < 75 years", "Age ≥ 75 years", d.AGE.ge(75)),
            ("Sex", "Male", "Female", d.GENDER.eq("Female")),
            ("APOE4", "APOE4 non-carrier", "APOE4 carrier", d.APOE4.ge(1)),
            ("BMI", "BMI < 25 kg/m²", "BMI ≥ 25 kg/m²", d.BMI.ge(25)),
        ]
        for gi, (variable, ref, alt, is_alt) in enumerate(subgroups):
            require(
                is_alt.notna().all() and is_alt.any() and (~is_alt).any(),
                "Validation failed: is_alt.notna().all() and is_alt.any() and (~is_alt).any()",
            )
            draws = []
            for si, (label, take) in enumerate(((ref, ~is_alt), (alt, is_alt))):
                y = d.loc[take, "y"].to_numpy(dtype=np.int64)
                p = d.loc[take, "prob"].to_numpy(dtype=float)
                rng = np.random.default_rng(
                    np.random.SeedSequence([BOOT_SEED, 10, ti, gi, si])
                )
                v = bootstrap_auc(p, boot_weights(y, rng))
                require(
                    len(v) == N_BOOT + 1
                    and np.isfinite(v).all()
                    and np.all((v >= 0) & (v <= 1)),
                    "Validation failed: len(v) == N_BOOT + 1 and np.isfinite(v).all() and np.all((v >= 0) & (v <= 1))",
                )
                require(
                    abs(v[0] - roc_auc_score(y, p)) < 1e-12,
                    "Validation failed: abs(v[0] - roc_auc_score(y, p)) < 1e-12",
                )
                draws.append(v)
                a, lo, hi = interval(v)
                n = len(y)
                pos = int(y.sum())
                neg = n - pos
                raw10.append(
                    dict(
                        task=task,
                        variable=variable,
                        subgroup=label,
                        n=n,
                        positive=pos,
                        negative=neg,
                        AUROC=a,
                        CI_low=lo,
                        CI_high=hi,
                    )
                )
                s10rows.append(
                    {
                        "Task": task_label(task),
                        "Clinical subgroup": label,
                        "N": n,
                        "Positive (n)": pos,
                        "Negative (n)": neg,
                        "AUROC (95% CI)": f"{fmt(a)} ({fmt(lo)}–{fmt(hi)})",
                    }
                )
            delta, lo, hi = interval(draws[1] - draws[0])
            rawdiff.append(
                dict(
                    task=task,
                    variable=variable,
                    reference=ref,
                    comparison=alt,
                    difference=delta,
                    CI_low=lo,
                    CI_high=hi,
                )
            )
            diffrows.append(
                {
                    "Task": task_label(task),
                    "Variable": variable,
                    "Group A": ref,
                    "Group B": alt,
                    "AUROC difference (B − A), 95% CI": ci_label(delta, lo, hi),
                }
            )
        print("task=", task, flush=True)
    s10, num10, diff, numdiff = map(pd.DataFrame, (s10rows, raw10, diffrows, rawdiff))
    require(
        len(s9) == len(s10) == 24 and len(diff) == 12 and (len(quality) == 15),
        "Validation failed: len(s9) == len(s10) == 24 and len(diff) == 12 and (len(quality) == 15)",
    )
    for task, (neg_label, pos_label) in TASKS.items():
        sums = (
            num10.loc[num10.task.eq(task)]
            .groupby("variable")[["positive", "negative"]]
            .sum()
        )
        require(
            len(sums) == 4
            and sums.positive.eq(data.DIAGNOSIS.eq(pos_label).sum()).all()
            and sums.negative.eq(data.DIAGNOSIS.eq(neg_label).sum()).all(),
            "Validation failed: len(sums) == 4 and sums.positive.eq(data.DIAGNOSIS.eq(pos_label).sum()).all() and sums.negative.eq(data.DIAGNOSIS.eq(neg_label).sum()).all()",
        )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = BASE / "16_S9_S10_nested" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    book = folder / "Tables_S9_S10.xlsx"
    archive = folder / f"report_S9_S10_{stamp}.zip"
    titles = [
        "Table S9. Single-Feature Ablation Results of the Robust FT-Transformer",
        "Table S10. Subgroup-Specific Classification Performance of the Robust FT-Transformer Across Three Diagnostic Tasks",
        "Between-Subgroup Differences in AUROC for the Robust FT-Transformer",
        "Three Largest Mean ΔAUROC Values per Task After Single-Feature Masking",
    ]
    notes = [
        "Note. We masked one feature at a time for all participants in each outer test fold using the learned mask token. BACC, SEN, SPE, and AUROC are reported as mean ± SD across the five outer folds of nested cross-validation. ΔAUROC is the mean within-fold difference between complete-input and masked-input AUROC, calculated before rounding. Positive values indicate a decrease after masking. Bold indicates the largest mean ΔAUROC in each task.",
        f"Note. AUROCs were calculated from pooled complete-input out-of-fold predictions. Percentile 95% CIs were estimated using {N_BOOT:,} bootstrap resamples stratified by diagnostic class within each subgroup. Predictions were held fixed. The positive class was AD for AD vs. CN and AD vs. MCI, and MCI for MCI vs. CN. APOE4 carriers had at least one ε4 allele. BMI, body mass index. CI, confidence interval.",
        f"Note. Positive values indicate higher AUROC in group B. We independently resampled participants within each subgroup and diagnostic class and calculated AUROC differences (B − A) in each of {N_BOOT:,} bootstrap iterations. Percentile 95% CIs are conditional on the fitted models and do not account for retraining or model selection. Intervals are unadjusted for multiple comparisons.",
        "Note. Features are ranked by the signed, unrounded mean ΔAUROC within each task. Complete and masked AUROCs are unweighted means across the same five outer folds.",
    ]
    publication = [
        ("Table S9", s9, [17, 20, 21, 21, 21, 21, 15]),
        ("Table S10", s10, [18, 29, 10, 17, 17, 30]),
        ("S10 differences", diff, [18, 15, 25, 25, 40]),
        ("S9 top 3", top3, [18, 9, 22, 22, 22, 16]),
    ]

    def make_book():
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        for j, (name, frame, widths) in enumerate(publication):
            ws = wb.create_sheet(name)
            n = len(widths)
            ws.sheet_view.showGridLines = False
            ws.freeze_panes = "C3"
            ws.sheet_properties.pageSetUpPr.fitToPage = True
            ws.page_setup.orientation = "landscape"
            ws.page_setup.paperSize = ws.PAPERSIZE_A4
            ws.page_setup.fitToHeight = 1
            ws.page_setup.fitToWidth = 1
            ws.page_margins.left = ws.page_margins.right = 0.28
            ws.page_margins.top = ws.page_margins.bottom = 0.38
            for k, width in enumerate(widths, 1):
                ws.column_dimensions[get_column_letter(k)].width = width
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n)
            c = ws.cell(1, 1, titles[j])
            c.font = Font(name="Calibri", size=13, bold=True, color="133752")
            c.alignment = Alignment(vertical="center", wrap_text=True)
            ws.row_dimensions[1].height = 38
            ws.append(list(frame.columns))
            ws.row_dimensions[2].height = 27
            for cell in ws[2]:
                cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="16445C")
                cell.alignment = Alignment(
                    horizontal="center", vertical="center", wrap_text=True
                )
            last_task = None
            for i, values in enumerate(frame.itertuples(index=False, name=None)):
                r = 3 + i
                ws.append(list(values))
                ws.row_dimensions[r].height = 19
                for k, cell in enumerate(ws[r], 1):
                    top = j == 0 and i in top_idx and (k == n)
                    cell.font = Font(
                        name="Calibri", size=11, bold=k == 1 or top, color="102D44"
                    )
                    cell.fill = PatternFill(
                        "solid", fgColor="E9F2F7" if i % 2 == 0 else "FFFFFF"
                    )
                    cell.alignment = Alignment(
                        horizontal="left" if k <= 2 else "center",
                        vertical="center",
                        indent=1 if k <= 2 else 0,
                    )
                    if values[0] != last_task:
                        cell.border = Border(top=Side(style="thin", color="577D90"))
                last_task = values[0]
            ws.auto_filter.ref = f"A2:{get_column_letter(n)}{2 + len(frame)}"
            end = 3 + len(frame)
            ws.merge_cells(start_row=end, start_column=1, end_row=end, end_column=n)
            c = ws.cell(end, 1, notes[j])
            c.alignment = Alignment(wrap_text=True, vertical="center")
            c.font = Font(name="Calibri", size=10, italic=True, color="243F52")
            ws.row_dimensions[end].height = 65
            ws.print_area = f"A1:{get_column_letter(n)}{end}"
        wb.save(book)
        wb.close()
        check = openpyxl.load_workbook(book, read_only=True)
        try:
            for name, frame, widths in publication:
                ws = check[name]
                require(
                    ws.max_row == len(frame) + 3 and ws.max_column == len(widths),
                    "Validation failed: ws.max_row == len(frame) + 3 and ws.max_column == len(widths)",
                )
                require(
                    list(
                        ws.iter_rows(
                            min_row=3, max_row=len(frame) + 2, values_only=True
                        )
                    )
                    == list(frame.itertuples(index=False, name=None)),
                    "Validation failed: list(ws.iter_rows(min_row=3, max_row=len(frame) + 2, values_only=True)) == list(frame.itertuples(index=False, name=None))",
                )
        finally:
            check.close()

    make_book()
    share = [book]
    exports = {
        "Table_S9": s9,
        "Table_S10": s10,
        "S10_differences": diff,
        "S9_top3": top3,
        "Table_S9_numeric": num9,
        "Table_S10_numeric": num10,
        "S10_differences_numeric": numdiff,
        "S9_outer_folds": folds,
        "Replay_check": pd.DataFrame(quality),
    }
    for stem, frame in exports.items():
        require(
            not set(map(str.lower, frame.columns))
            & {"rid", "ptid", "prob", "y", "y_true", "y_prob"},
            "Validation failed: not set(map(str.lower, frame.columns)) & {'rid', 'ptid', 'prob', 'y', 'y_true', 'y_prob'}",
        )
        path = folder / (stem + ".csv")
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        require(
            pd.read_csv(path).shape == frame.shape,
            "Validation failed: pd.read_csv(path).shape == frame.shape",
        )
        share.append(path)
    foot = folder / "Titles_and_notes.txt"
    foot.write_text(
        "\n\n".join((t + "\n" + n for t, n in zip(titles, notes))), encoding="utf-8-sig"
    )
    settings = folder / "Analysis_settings.json"
    settings.write_text(
        json.dumps(
            dict(
                model=MODEL,
                version=cfg["version"],
                train_seed=SEED,
                outer=5,
                inner=5,
                device=str(DEV),
                bootstrap_replicates=N_BOOT,
                bootstrap_seed=BOOT_SEED,
                versions=versions,
                bootstrap="Independent within each subgroup and diagnostic class. Percentile 95% CI. Fixed OOF predictions.",
                rng="NumPy default_rng with SeedSequence([bootstrap_seed,10,task_id,variable_id,group_id]), zero-based indices.",
                task_order=list(TASKS),
                variable_order=["Age", "Sex", "APOE4", "BMI"],
                group_order=["A", "B"],
                prediction_cutoff=0.5,
                SD_ddof=1,
                contrast="AUROC B minus A",
                ablation="Complete minus masked AUROC",
                participants=1902,
                checkpoints=len(quality),
                OOF_records=len(oof),
                retrained=False,
                s9_rows=len(s9),
                s10_rows=len(s10),
                contrasts=len(diff),
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    share.extend([foot, settings])
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for file in share:
            z.write(file, arcname=file.name)
    with zipfile.ZipFile(archive) as z:
        require(
            z.testzip() is None and z.namelist() == [p.name for p in share],
            "Validation failed: z.testzip() is None and z.namelist() == [p.name for p in share]",
        )
    for j, (_, table, _) in enumerate(publication[:3]):
        print("\n" + titles[j])
        print(
            table.to_string(index=False, max_rows=None, max_cols=None, line_width=300)
        )
        print(notes[j])
    print(
        "len(s9)=",
        len(s9),
        "len(s10)=",
        len(s10),
        "len(diff)=",
        len(diff),
        "time.monotonic() - started=",
        time.monotonic() - started,
    )
    print("Excel:", book)
    print(folder)
    print(archive)
    return dict(
        S9=s9,
        S10=s10,
        S10_differences=diff,
        S9_top3=top3,
        folder=folder,
        excel=book,
        zip=archive,
    )


if __name__ == "__main__":
    S910_RESULTS = run_s9_s10(S910_BASE, S910_RUN, S910_DEVICE, S910_BOOT, S910_SEED)
