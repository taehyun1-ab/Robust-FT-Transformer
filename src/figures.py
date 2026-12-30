from src.paths import workspace, run_name, unique
from pathlib import Path

FIG_BASE = workspace()
FIG_RUN = run_name()
FIG_DEVICE = "auto"
FIG_SHAP = "exact"
FIG_BATCH = 2048
FIG_DPI = 600
FIG_SHOW = False
FIG_USE_CACHE = True


def make_nested_figures(BASE, RUN_NAME, DEVICE, METHOD, BATCH, DPI, SHOW, USE_CACHE):
    import os, io, json, math, time, zipfile, hashlib, platform
    from datetime import datetime
    import numpy as np
    import pandas as pd
    import torch, sklearn, joblib
    from torch import nn
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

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
    LABELS = ["SEX" if k == "GENDER" else k for k in FULL]
    TASKS = {
        "AD_vs_CN": ("CN", "AD"),
        "AD_vs_MCI": ("MCI", "AD"),
        "MCI_vs_CN": ("CN", "MCI"),
    }
    MODEL = "RobustFT"
    OUTER = INNER = 5
    N_BG, N_EXPLAIN = (50, 100)
    N_BOOT, BOOT_SEED = (2000, 20261228)
    N_QUANTILES, ECE_BINS = (8, 10)

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def task_label(task):
        return task.replace("_vs_", " vs. ")

    require(
        METHOD in ("exact", "permutation"),
        "Validation failed: METHOD in ('exact', 'permutation')",
    )
    require(
        DEV.type in ("cpu", "cuda")
        and (DEV.type != "cuda" or torch.cuda.is_available()),
        "Validation failed: DEV.type in ('cpu', 'cuda') and (DEV.type != 'cuda' or torch.cuda.is_available())",
    )
    require(
        isinstance(BATCH, int) and BATCH > 0 and (72 <= DPI <= 1200),
        "Validation failed: isinstance(BATCH, int) and BATCH > 0 and (72 <= DPI <= 1200)",
    )
    print(f"Nested CV | {DEV} | RobustFT | {METHOD} | {SOURCE.parent}", flush=True)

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

        def tokens(self, x, mask):
            num = x[:, : self.nc, None] * self.cont_weight + self.cont_bias
            cats = [
                emb(x[:, self.nc + i].long())[:, None, :]
                for i, emb in enumerate(self.cat_embeddings)
            ]
            z = torch.cat([num] + cats, dim=1)
            if hasattr(self, "feature_mask_token"):
                z = torch.where(mask.unsqueeze(-1), self.feature_mask_token, z)
            seq = torch.cat([self.cls_token.expand(len(x), -1, -1), z], dim=1)
            return seq

        def forward(self, x, mask):
            return self.classifier(self.transformer(self.tokens(x, mask))[:, 0, :])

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
        matplotlib=mpl.__version__,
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
        require(
            full.shape == y.shape and ((full >= 0) & (full <= 1)).all(),
            "Validation failed: full.shape == y.shape and ((full >= 0) & (full <= 1)).all()",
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
        require(
            list(pre.enc.categories_[0]) == ["Female", "Male"]
            and list(pre.enc.categories_[1]) == ["0", "1", "2"],
            "Validation failed: list(pre.enc.categories_[0]) == ['Female', 'Male'] and list(pre.enc.categories_[1]) == ['0', '1', '2']",
        )
        return (
            model.to(DEV).eval(),
            pre.apply(dev),
            pre.apply(test),
            full,
            next((r for r in cached["metrics"] if r["condition"] == "Full")),
            meta["sha256"],
        )

    OUTPUT = BASE / "17_Nested_Figures" / RUN_NAME
    CACHE = OUTPUT / "PRIVATE_do_not_share" / ("shap_" + METHOD)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUTPUT / f"{stamp}_{METHOD}"
    folder.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(folder, flush=True)
    files = []

    def save_csv(name, frame):
        require(
            len(frame) > 0 and (not frame.isna().any().any()),
            "Validation failed: len(frame) > 0 and (not frame.isna().any().any())",
        )
        require(
            not set(map(str.lower, frame.columns))
            & {"ptid", "rid", "y", "prob", "y_true", "y_prob"},
            "Validation failed: not set(map(str.lower, frame.columns)) & {'ptid', 'rid', 'y', 'prob', 'y_true', 'y_prob'}",
        )
        path = folder / (name + ".csv")
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        files.append(path)

    STYLE = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#383D42",
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": "#202328",
        "xtick.color": "#202328",
        "ytick.color": "#202328",
        "axes.labelcolor": "#202328",
        "axes.unicode_minus": True,
        "savefig.transparent": False,
    }

    def canvas(w, h):
        fig = Figure(figsize=(w, h), dpi=104, layout="none")
        FigureCanvasAgg(fig)
        return fig

    def publish(fig, name):
        for ext in ("png", "pdf"):
            path = folder / (name + "." + ext)
            fig.savefig(
                path,
                format=ext,
                dpi=DPI,
                bbox_inches="tight",
                pad_inches=0.1,
                facecolor="white",
                metadata={"CreationDate": None} if ext == "pdf" else {},
            )
            files.append(path)
        if SHOW:
            try:
                from IPython import get_ipython
                from IPython.display import Image as ShowImage, display

                if get_ipython() is not None:
                    with io.BytesIO() as temp:
                        fig.savefig(
                            temp,
                            format="png",
                            dpi=110,
                            bbox_inches="tight",
                            pad_inches=0.1,
                        )
                        display(
                            ShowImage(
                                data=temp.getvalue(),
                                width=min(1350, int(fig.get_figwidth() * 100)),
                            )
                        )
            except ImportError:
                pass
        fig.clear()
        print("name=", name, flush=True)

    @torch.inference_mode()
    def probability(model, x):
        xx = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=DEV)
        out = torch.empty(len(xx), dtype=torch.float32, device=DEV)
        for a in range(0, len(xx), BATCH):
            q = xx[a : a + BATCH]
            out[a : a + len(q)] = model(
                q, torch.zeros_like(q, dtype=torch.bool)
            ).softmax(1)[:, 1]
        p = out.cpu().numpy().astype(np.float64)
        require(
            np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(),
            "Validation failed: np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()",
        )
        return p

    @torch.inference_mode()
    def last_attention(model, x):
        x = torch.as_tensor(x, device=DEV)
        z = model.tokens(x, torch.zeros_like(x, dtype=torch.bool))
        layers = model.transformer.layers
        for j in range(len(layers) - 1):
            z = layers[j](z)
        last = layers[-1]
        h = last.norm1(z) if last.norm_first else z
        _, a = last.self_attn(h, h, h, need_weights=True, average_attn_weights=False)
        w = a[:, :, 0, :].cpu().numpy().astype(float)
        require(
            w.shape == (len(x), last.self_attn.num_heads, 9)
            and np.allclose(w.sum(2), 1.0, atol=2e-06),
            "Validation failed: w.shape == (len(x), last.self_attn.num_heads, 9) and np.allclose(w.sum(2), 1.0, atol=2e-06)",
        )
        return (w.mean(axis=(0, 1)), len(layers), last.self_attn.num_heads)

    def calibration(y, p):
        bins = np.minimum((p * ECE_BINS).astype(int), ECE_BINS - 1)
        ece = sum((abs(np.sum((p - y)[bins == j])) for j in range(ECE_BINS))) / len(p)
        return (float(np.mean((p - y) ** 2)), float(ece))

    records = []
    held_out = []
    att_rows = []
    audit_rows = []
    for (task, fold), (dev, _, _, test, y) in plans.items():
        tag = f"{task} fold {fold}"
        model, xdev, x, full, rec, weight_hash = restore(task, fold, dev, test, y)
        current = probability(model, x)
        err = float(np.max(np.abs(current - full)))
        require(err <= 2e-05, "Validation failed: err <= 2e-05")
        brier, ece = calibration(y, full)
        require(
            rec["n"] == len(y)
            and abs(rec["Brier"] - brier) < 1e-10
            and (abs(rec["ECE"] - ece) < 1e-10)
            and (abs(rec["AUROC"] - roc_auc_score(y, full)) < 1e-10),
            "Validation failed: rec['n'] == len(y) and abs(rec['Brier'] - brier) < 1e-10 and (abs(rec['ECE'] - ece) < 1e-10) and (abs(rec['AUROC'] - roc_auc_score(y, full)) < 1e-10)",
        )
        records.append(dict(task=task, outer=fold, n=len(y), Brier=brier, ECE=ece))
        held_out.append(
            test[["RID", "AGE", "GENDER", "APOE4", "BMI"]].assign(
                task=task, outer=fold, y=y, prob=full
            )
        )
        w, depth, heads = last_attention(model, x)
        for name, v in zip(LABELS, w[1:]):
            att_rows.append(
                dict(
                    task=task,
                    outer=fold,
                    n=len(y),
                    last_layer=depth,
                    heads=heads,
                    feature=name,
                    attention=v,
                )
            )
        audit_rows.append(
            dict(
                task=task,
                outer=fold,
                n=len(y),
                max_abs_prob_error=err,
                last_layer=depth,
                heads=heads,
                CLS_self_attention=w[0],
                sum_feature_attention=w[1:].sum(),
            )
        )
        del model
        print(
            "len(records)=",
            len(records),
            "tag=",
            tag,
            "depth=",
            depth,
            "heads=",
            heads,
            flush=True,
        )
    oof = pd.concat(held_out, ignore_index=True)
    require(
        len(oof) == 3804
        and (not oof.duplicated(["task", "RID"]).any())
        and (len(records) == 15),
        "Validation failed: len(oof) == 3804 and (not oof.duplicated(['task', 'RID']).any()) and (len(records) == 15)",
    )
    save_csv("Model_replay_checks", pd.DataFrame(audit_rows))
    atf = pd.DataFrame(att_rows)
    att = atf.groupby(["task", "feature"], as_index=False, sort=False).agg(
        mean_attention=("attention", "mean"),
        SD_across_folds=("attention", "std"),
        n_folds=("outer", "nunique"),
    )
    require(
        len(att) == 24 and att.n_folds.eq(5).all(),
        "Validation failed: len(att) == 24 and att.n_folds.eq(5).all()",
    )
    att["rank"] = (
        att.groupby("task")
        .mean_attention.rank(method="min", ascending=False)
        .astype(int)
    )
    att = att.sort_values(["task", "rank"])
    save_csv("Figure3_attention_by_fold", atf)
    save_csv("Figure3_attention", att)
    table = att.pivot(index="feature", columns="task", values="mean_attention")[
        list(TASKS)
    ]
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    print("CLS-to-feature attention (mean of five folds)\n", table.round(6).to_string())
    with mpl.rc_context(STYLE):
        fig = canvas(5.0, 5.7)
        axes = fig.subplots(1, 3, sharey=True)
        lo, hi = (table.to_numpy().min(), table.to_numpy().max())
        if np.isclose(lo, hi):
            lo, hi = (lo - 0.0001, hi + 0.0001)
        norm = Normalize(vmin=lo, vmax=hi)
        for i, (task, ax) in enumerate(zip(TASKS, axes)):
            im = ax.imshow(
                table[[task]].to_numpy(),
                norm=norm,
                cmap="viridis",
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_title(("(a)", "(b)", "(c)")[i], fontsize=12, pad=9)
            ax.set_xticks([])
            ax.set_yticks(np.arange(8), table.index)
            ax.tick_params(axis="y", length=0, pad=7, labelleft=i == 0)
            ax.hlines(np.arange(0.5, 7.5), -0.5, 0.5, colors="white", linewidth=0.9)
            for sp in ax.spines.values():
                sp.set_color("#90969b")
        fig.subplots_adjust(left=0.26, right=0.82, bottom=0.04, top=0.93, wspace=0.21)
        cb = fig.colorbar(im, cax=fig.add_axes([0.86, 0.16, 0.033, 0.65]))
        cb.ax.tick_params(labelsize=9)
        publish(fig, "Figure3_Attention")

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

    subgroups_numeric = []
    contrasts = []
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
                subgroups_numeric.append(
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
            delta, lo, hi = interval(draws[1] - draws[0])
            contrasts.append(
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
        print("task=", task, flush=True)
    sub = pd.DataFrame(subgroups_numeric)
    dif = pd.DataFrame(contrasts)
    require(
        len(sub) == 24 and len(dif) == 12,
        "Validation failed: len(sub) == 24 and len(dif) == 12",
    )
    for task, (neg, pos) in TASKS.items():
        totals = (
            sub.loc[sub.task == task]
            .groupby("variable")[["positive", "negative"]]
            .sum()
        )
        require(
            totals.positive.eq(data.DIAGNOSIS.eq(pos).sum()).all()
            and totals.negative.eq(data.DIAGNOSIS.eq(neg).sum()).all(),
            "Validation failed: totals.positive.eq(data.DIAGNOSIS.eq(pos).sum()).all() and totals.negative.eq(data.DIAGNOSIS.eq(neg).sum()).all()",
        )
    prev = unique(BASE / "16_S9_S10_nested", "*/Table_S10_numeric.csv")
    if prev.is_file():
        old = pd.read_csv(prev, float_precision="round_trip", encoding="utf-8-sig")
        pd.testing.assert_frame_equal(
            old[sub.columns],
            sub,
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-11,
            obj=" S11  Figure 4",
        )
        print("Stage checkpoint reached.")
    save_csv("Figure4_Table_S11", sub)
    save_csv("Figure4_subgroup_differences", dif)
    print("Table S11 | 95% CIs\n" + sub.round(4).to_string(index=False))
    print(
        "AUROC differences | second group minus first group\n"
        + dif.round(4).to_string(index=False)
    )

    def draw_subgroups(sub):
        names = [
            "AGE  |  < 75 years",
            "AGE  |  ≥ 75 years",
            "SEX  |  Male",
            "SEX  |  Female",
            "APOE4  |  0 (non-carrier)",
            "APOE4  |  ≥ 1 (carrier)",
            "BMI  |  < 25 kg/m²",
            "BMI  |  ≥ 25 kg/m²",
        ]
        xx = min(0.9, np.floor(sub.CI_low.min() * 50) / 50)
        ticks = np.linspace(0.9, 1, 6) if xx == 0.9 else np.linspace(xx, 1, 5)
        pos = np.arange(8)[::-1]
        with mpl.rc_context(STYLE):
            fig = canvas(14.6, 5.2)
            axes = fig.subplots(1, 3, sharex=True, sharey=True)
            for i, (task, ax) in enumerate(zip(TASKS, axes)):
                a = sub.loc[sub.task == task]
                require(
                    a.variable.tolist()
                    == ["Age", "Age", "Sex", "Sex", "APOE4", "APOE4", "BMI", "BMI"],
                    "Validation failed: a.variable.tolist() == ['Age', 'Age', 'Sex', 'Sex', 'APOE4', 'APOE4', 'BMI', 'BMI']",
                )
                for j, (row, yy) in enumerate(zip(a.itertuples(), pos)):
                    if j % 2 == 0:
                        ax.axhspan(yy - 0.5, yy + 0.5, color="#f1f6fa", zorder=0)
                    ax.hlines(
                        yy,
                        row.CI_low,
                        row.CI_high,
                        color="#235b80",
                        linewidth=1.55,
                        zorder=3,
                    )
                    ax.vlines(
                        [row.CI_low, row.CI_high],
                        yy - 0.075,
                        yy + 0.075,
                        color="#235b80",
                        linewidth=1,
                        zorder=3,
                    )
                    ax.scatter(row.AUROC, yy, s=31, color="#235b80", zorder=4)
                ax.set_yticks(pos, names)
                ax.tick_params(axis="y", left=False, labelleft=i == 0, pad=8)
                ax.set_ylim(-0.65, 7.65)
                ax.set_xlim(xx, 1.0 + (1.0 - xx) * 0.045)
                ax.set_xticks(ticks)
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.grid(axis="x", color="#d6e2ec", lw=0.8)
                ax.set_axisbelow(True)
                ax.set_title(task_label(task), fontsize=12, fontweight="bold", pad=9)
                ax.set_xlabel("AUROC (95% bootstrap CI)")
            axes[0].set_ylabel("Clinical subgroup", fontweight="bold", labelpad=12)
            fig.subplots_adjust(
                left=0.205, right=0.99, top=0.91, bottom=0.13, wspace=0.12
            )
            publish(fig, "Figure4_Subgroups")

    draw_subgroups(sub)
    cal = pd.DataFrame(records)
    avg = cal.groupby("task", sort=False, as_index=False).agg(
        n=("n", "sum"), Brier=("Brier", "mean"), ECE=("ECE", "mean")
    )
    bins = []
    for task in TASKS:
        part = oof.loc[oof.task.eq(task), ["y", "prob"]].copy()
        ids = pd.qcut(part.prob, q=N_QUANTILES, labels=False, duplicates="drop")
        if ids.isna().all():
            ids = pd.Series(0, index=part.index)
        require(not ids.isna().any(), "Validation failed: not ids.isna().any()")
        for k, (_, g) in enumerate(part.groupby(ids, sort=True), 1):
            bins.append(
                dict(
                    task=task,
                    bin=k,
                    n=len(g),
                    predicted=g.prob.mean(),
                    observed=g.y.mean(),
                    predicted_minus_observed=g.prob.mean() - g.y.mean(),
                )
            )
    bins = pd.DataFrame(bins)
    require(bins.n.sum() == len(oof), "Validation failed: bins.n.sum() == len(oof)")
    save_csv("Figure5_Brier_ECE_by_fold", cal)
    save_csv("Figure5_Brier_ECE_means", avg)
    save_csv("Figure5_reliability_bins", bins)
    print(
        "Brier & ECE | five outer-fold means\n"
        + avg.to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print("Pooled OOF | quantile bins\n" + bins.round(5).to_string(index=False))
    with mpl.rc_context(STYLE):
        fig = canvas(13.6, 4.35)
        axes = fig.subplots(1, 3, sharex=True, sharey=True)
        for task, ax in zip(TASKS, axes):
            b = bins.loc[bins.task.eq(task)]
            ax.plot(
                [0, 1],
                [0, 1],
                ls="--",
                lw=1.25,
                color="#686868",
                label="Perfect calibration",
            )
            ax.plot(
                b.predicted,
                b.observed,
                color="#245f84",
                marker="o",
                ms=4.4,
                lw=1.8,
                clip_on=False,
                label="Robust FT (raw)",
                zorder=4,
            )
            ax.set(
                xlim=(0, 1),
                ylim=(0, 1),
                xlabel="Mean predicted probability",
                title=task_label(task),
            )
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.grid(color="#d9dee2", alpha=0.55)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Observed positive fraction")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )
        fig.subplots_adjust(left=0.06, right=0.985, bottom=0.15, top=0.79, wspace=0.16)
        publish(fig, "Figure5_Calibration")
    F = len(FULL)
    bits = 1 << np.arange(F)
    masks = np.arange(1 << F)[:, None] & bits[None, :] != 0
    weights = np.zeros((1 << F, F), dtype=np.float64)
    for j in range(F):
        for s in np.flatnonzero(~masks[:, j]):
            k = int(masks[s].sum())
            w = 1.0 / (F * math.comb(F - 1, k))
            weights[s, j] = -w
            weights[s | int(bits[j]), j] = w
    require(
        np.allclose(weights.sum(0), 0.0) and np.allclose(masks.T @ weights, np.eye(F)),
        "Validation failed: np.allclose(weights.sum(0), 0.0) and np.allclose(masks.T @ weights, np.eye(F))",
    )

    def compute_shap(predict, X, B, draw_seed, method):
        n, nb = (len(X), len(B))
        z = np.vstack([X, B])
        require(
            F == 8 and n + nb <= 256 and (z.shape == (n + nb, 8)),
            "Validation failed: F == 8 and n + nb <= 256 and (z.shape == (n + nb, 8))",
        )
        lookup = np.empty((F, 256), dtype=z.dtype)
        labels = np.empty(z.shape, dtype=np.uint8)
        for j in range(F):
            uniq, idx = np.unique(z[:, j], return_inverse=True)
            lookup[j, : len(uniq)] = uniq
            labels[:, j] = idx
        keys = labels.view(np.uint64).reshape(-1)
        keep = (
            np.ascontiguousarray(masks.astype(np.uint8) * 255)
            .view(np.uint64)
            .reshape(-1)
        )
        if method == "exact":
            use = keep[None, :, None]
        else:
            rng = np.random.default_rng(draw_seed)
            perm = np.stack([rng.permutation(F) for _ in range(n)])
            path = np.concatenate(
                [np.zeros((n, 1), int), np.cumsum(bits[perm], axis=1)], axis=1
            )
            chain = np.concatenate([path, (1 << F) - 1 ^ path[:, 1:]], axis=1)
            use = keep[chain][:, :, None]
        mixed = keys[:n, None, None] & use | keys[None, None, n:] & ~use
        packed, inv = np.unique(mixed.ravel(), return_inverse=True)
        codes = packed.view(np.uint8).reshape(-1, F)
        hybrid = lookup[np.arange(F), codes]
        values = (
            predict(hybrid)[inv].reshape(mixed.shape).mean(axis=2, dtype=np.float64)
        )
        if method == "exact":
            phi = values @ weights
            pred = values[:, -1]
        else:
            delta = np.diff(values, axis=1)
            phi = np.empty((n, F), dtype=np.float64)
            phi[np.arange(n)[:, None], perm] = (delta[:, :F] - delta[:, F:]) / 2
            pred = values[:, F]
        require(
            np.allclose(values[:, 0], values[0, 0], rtol=0, atol=1e-12),
            "Validation failed: np.allclose(values[:, 0], values[0, 0], rtol=0, atol=1e-12)",
        )
        baseline = values[0, 0]
        require(
            np.max(np.abs(baseline + phi.sum(1) - pred)) < 1e-09,
            "Validation failed: np.max(np.abs(baseline + phi.sum(1) - pred)) < 1e-09",
        )
        return (phi, float(baseline), len(packed))

    def shap_fold(task, fold):
        dev, _, _, test, y = plans[task, fold]
        model, xd, x, full, _, weight_hash = restore(task, fold, dev, test, y)
        bg = np.random.default_rng(SEED + fold).choice(len(xd), N_BG, replace=False)
        ids = np.random.default_rng(SEED + 1000 + fold).choice(
            len(x), N_EXPLAIN, replace=False
        )
        X, B = (x[ids], xd[bg])
        draw_seed = SEED + 10000 * (1 + list(TASKS).index(task)) + fold
        require(
            set(test.RID.iloc[ids]).isdisjoint(dev.RID.iloc[bg]),
            "Validation failed: set(test.RID.iloc[ids]).isdisjoint(dev.RID.iloc[bg])",
        )
        marker = (
            "r2_shap_v1",
            task,
            fold,
            weight_hash,
            METHOD,
            draw_seed,
            N_BG,
            N_EXPLAIN,
            str(DEV),
            BATCH,
            versions["torch"],
            versions["numpy"],
        )
        signature = hashlib.sha256(
            repr(marker).encode() + B.tobytes() + X.tobytes() + full[ids].tobytes()
        ).hexdigest()
        cache = CACHE / f"{task}_outer{fold}_{signature[:22]}.npz"
        hit = USE_CACHE and cache.is_file()
        if hit:
            with np.load(cache, allow_pickle=False) as ar:
                require(
                    str(ar["signature"].item()) == signature,
                    "Validation failed: str(ar['signature'].item()) == signature",
                )
                phi, baseline, unique_n = (
                    ar["phi"],
                    float(ar["baseline"].item()),
                    int(ar["unique_n"].item()),
                )
                require(
                    hashlib.sha256(phi.tobytes()).hexdigest()
                    == str(ar["digest"].item()),
                    "Validation failed: hashlib.sha256(phi.tobytes()).hexdigest() == str(ar['digest'].item())",
                )
        else:
            phi, baseline, unique_n = compute_shap(
                lambda a: probability(model, a), X, B, draw_seed, METHOD
            )
        require(
            phi.shape == X.shape and np.isfinite(phi).all(),
            "Validation failed: phi.shape == X.shape and np.isfinite(phi).all()",
        )
        err = float(np.max(np.abs(baseline + phi.sum(1) - full[ids])))
        bgerr = abs(baseline - float(probability(model, B).mean()))
        require(max(err, bgerr) < 5e-05, "Validation failed: max(err, bgerr) < 5e-05")
        if not hit:
            temp = cache.with_suffix("." + stamp + ".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(
                    f,
                    signature=signature,
                    phi=phi,
                    baseline=baseline,
                    unique_n=unique_n,
                    digest=hashlib.sha256(phi.tobytes()).hexdigest(),
                )
            os.replace(temp, cache)
        colors = test.iloc[ids][FULL].copy()
        colors["GENDER"] = colors.GENDER.map({"Female": 0, "Male": 1})
        check = dict(
            task=task,
            outer=fold,
            n_explained=N_EXPLAIN,
            n_background=N_BG,
            baseline=baseline,
            unique_model_inputs=unique_n,
            max_additivity_error=err,
            background_error=bgerr,
        )
        return (phi, colors.to_numpy(dtype=float), check, hit)

    phi_data = {t: [] for t in TASKS}
    color_data = {t: [] for t in TASKS}
    shap_by_fold = []
    shap_audit = []
    elapsed = []
    print(
        f"Figure 2 | {METHOD} | {N_BG} background × {N_EXPLAIN} test per fold",
        flush=True,
    )
    for i, (task, fold) in enumerate(plans, 1):
        tick = time.monotonic()
        phi, raw, check, hit = shap_fold(task, fold)
        seconds = time.monotonic() - tick
        if not hit:
            elapsed.append(seconds)
        phi_data[task].append(phi)
        color_data[task].append(raw)
        shap_audit.append(check)
        for name, value in zip(LABELS, np.abs(phi).mean(axis=0)):
            shap_by_fold.append(
                dict(task=task, outer=fold, feature=name, mean_abs_SHAP=value)
            )
        eta = (
            f"Estimated minutes remaining: {np.mean(elapsed) * (15 - i) / 60:.1f}"
            if elapsed and i < 15
            else ""
        )
        print("Stage checkpoint reached.", flush=True)
    save_csv("Figure2_SHAP_checks", pd.DataFrame(shap_audit))
    save_csv("Figure2_SHAP_by_fold", pd.DataFrame(shap_by_fold))
    ranks = []
    positions = {}
    for task in TASKS:
        v = np.vstack(phi_data[task])
        c = np.vstack(color_data[task])
        require(
            v.shape == c.shape == (5 * N_EXPLAIN, 8),
            "Validation failed: v.shape == c.shape == (5 * N_EXPLAIN, 8)",
        )
        phimean = np.abs(v).mean(0)
        positions[task] = np.argsort(-phimean, kind="stable")
        for r, j in enumerate(positions[task], 1):
            q1, q3 = np.quantile(c[:, j], [0.25, 0.75])
            if q1 == q3:
                q1, q3 = (c[:, j].min(), c[:, j].max())
            left = c[:, j] <= q1
            right = c[:, j] >= q3
            ranks.append(
                dict(
                    task=task,
                    rank=r,
                    feature=LABELS[j],
                    mean_abs_SHAP=phimean[j],
                    mean_SHAP_low_value=v[left, j].mean(),
                    mean_SHAP_high_value=v[right, j].mean(),
                    n_low=int(left.sum()),
                    n_high=int(right.sum()),
                )
            )
    importance = pd.DataFrame(ranks)
    print(
        "Figure 2 | mean absolute SHAP\n" + importance.round(6).to_string(index=False)
    )
    save_csv("Figure2_SHAP_importance", importance)

    def swarm_offsets(a, xlim, rng):
        nb = 84
        b = np.clip(
            np.floor((a - xlim[0]) * nb / (xlim[1] - xlim[0])).astype(int), 0, nb - 1
        )
        dy = np.zeros(len(a))
        for k in np.unique(b):
            idx = rng.permutation(np.flatnonzero(b == k))
            levels = np.arange(len(idx))
            z = (levels + 1) // 2 * np.where(levels % 2, 1, -1)
            dy[idx] = z * min(0.075, 0.365 / max(1, int(np.max(np.abs(z)))))
        return dy

    with mpl.rc_context(STYLE):
        cm = LinearSegmentedColormap.from_list(
            "feature_value", ["#008bfb", "#444ccc", "#9e2a9a", "#ff0051"]
        )
        fig = canvas(16.5, 4.45)
        axes = fig.subplots(1, 3)
        for i, (task, ax) in enumerate(zip(TASKS, axes)):
            v = np.vstack(phi_data[task])
            c = np.vstack(color_data[task])
            rng = np.random.default_rng(SEED + 2000 + i)
            order = positions[task]
            xlo, xhi = (min(0.0, v.min()), max(0.0, v.max()))
            pad = max((xhi - xlo) * 0.048, 0.002)
            lim = (xlo - pad, xhi + pad)
            ax.set_xlim(*lim)
            ax.set_ylim(F - 0.4, -0.6)
            ax.axvline(0, color="#9fa7ae", lw=1.0, zorder=1)
            for row, j in enumerate(order):
                ax.axhline(row, color="#d8dcdf", ls=(0, (1.8, 2.8)), lw=0.7, zorder=0)
                low, high = np.quantile(c[:, j], [0.05, 0.95])
                if low == high:
                    low, high = (c[:, j].min(), c[:, j].max())
                color = (
                    np.clip((c[:, j] - low) / (high - low), 0, 1)
                    if high > low
                    else np.full(len(c), 0.5)
                )
                dy = swarm_offsets(v[:, j], lim, rng)
                idx = rng.permutation(len(v))
                ax.scatter(
                    v[idx, j],
                    row + dy[idx],
                    c=color[idx],
                    cmap=cm,
                    vmin=0,
                    vmax=1,
                    s=6.0,
                    alpha=0.86,
                    edgecolors="none",
                    linewidths=0,
                    zorder=3,
                )
            ax.set_yticks(np.arange(F), [LABELS[j] for j in order])
            ax.tick_params(axis="y", length=0, pad=5, labelsize=10)
            ax.tick_params(axis="x", labelsize=10, length=3)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.set_xlabel("SHAP value", labelpad=3)
            ax.text(
                0.5,
                -0.227,
                ["(a)", "(b)", "(c)"][i],
                ha="center",
                va="top",
                fontsize=12,
                transform=ax.transAxes,
            )
            for edge in ("left", "right", "top"):
                ax.spines[edge].set_visible(False)
        fig.subplots_adjust(
            left=0.073, right=0.943, top=0.975, bottom=0.235, wspace=0.43
        )
        cb = fig.colorbar(
            mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cm),
            cax=fig.add_axes([0.957, 0.27, 0.006, 0.67]),
        )
        cb.outline.set_visible(False)
        cb.set_ticks([0, 1], labels=["Low", "High"])
        cb.ax.tick_params(length=0, pad=5, labelsize=10)
        cb.set_label("Feature value", labelpad=4)
        publish(fig, "Figure2_SHAP")
    settings = dict(
        run=RUN_NAME,
        model=MODEL,
        versions=versions,
        device=str(DEV),
        seed=SEED,
        positive_class={t: v[1] for t, v in TASKS.items()},
        panel_order=list(TASKS),
        features=LABELS,
        dpi=DPI,
        batch=BATCH,
        outer_folds=OUTER,
        inner_folds=INNER,
        inputs="complete",
        shap=dict(
            method=METHOD,
            coalitions_per_subject=2**F if METHOD == "exact" else 2 * F + 1,
            output="positive-class probability (identity link)",
            estimand="v(S)=mean over background rows b of f(x_S, b_complement); no learned mask token",
            background_per_fold=N_BG,
            test_per_fold=N_EXPLAIN,
            sampling="without replacement per outer fold, numpy default_rng; fold numbers 1 through 5",
            seed_background="seed + fold",
            seed_test="seed + 1000 + fold",
            aggregation="out-of-fold values pooled per task; rank by mean absolute contribution",
            colors="raw values, clipped at 5th and 95th percentiles per feature and task, min/max fallback; SEX: Female=0, Male=1",
        ),
        attention="final layer CLS row, exclude CLS column without renormalization, average over heads and subjects then equally over folds",
        subgroups=dict(
            estimator="pooled out-of-fold AUROC",
            interval="95% stratified bootstrap, fixed predictions",
            bootstrap_seed=BOOT_SEED,
            n_bootstrap=N_BOOT,
        ),
        calibration=dict(
            curve="pooled out-of-fold, quantiles with duplicate edges removed",
            requested_bins=N_QUANTILES,
            reported_scores="unweighted mean across outer folds",
            ece_equal_width_bins=ECE_BINS,
        ),
    )
    manifest = folder / "Analysis_settings.json"
    manifest.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    files.append(manifest)
    require(
        len(files) == len(set(files))
        and all(
            (f.parent == folder and f.is_file() and f.stat().st_size for f in files)
        ),
        "Validation failed: len(files) == len(set(files)) and all((f.parent == folder and f.is_file() and f.stat().st_size for f in files))",
    )
    archive = folder / f"report_Figures_{stamp}_{METHOD}.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, arcname=f.name)
    with zipfile.ZipFile(archive) as z:
        require(
            z.testzip() is None and set(z.namelist()) == {f.name for f in files},
            "Validation failed: z.testzip() is None and set(z.namelist()) == {f.name for f in files}",
        )
    print("METHOD=", METHOD, "time.monotonic() - started=", time.monotonic() - started)
    print(folder)
    print(archive)
    print("Stage checkpoint reached.")
    return dict(folder=folder, zip=archive)


def _run_nested_figures():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        return make_nested_figures(
            FIG_BASE,
            FIG_RUN,
            FIG_DEVICE,
            FIG_SHAP,
            FIG_BATCH,
            FIG_DPI,
            FIG_SHOW,
            FIG_USE_CACHE,
        )


if __name__ == "__main__":
    FIG_RESULTS = _run_nested_figures()
