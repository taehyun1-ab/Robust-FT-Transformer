import numpy as np
import pandas as pd
import hashlib
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata
from src.paths import workspace

SEED = 17
OUTER = INNER = 5
REPEATS = 100
EXTRA = {3, 6}
DATA = workspace() / "dataframe1.csv"
RAW = BASE = workspace()
CONT = ["AGE", "CDRSB", "FAQTOTAL", "MMSCORE", "BMI", "PULSE"]
CAT = ["GENDER", "APOE4"]
FULL = CONT + CAT
COG = ["CDRSB", "FAQTOTAL", "MMSCORE"]
TASKS = {
    "AD_vs_CN": ("CN", "AD"),
    "AD_vs_MCI": ("MCI", "AD"),
    "MCI_vs_CN": ("CN", "MCI"),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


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
        self.num = COG if family == "LR" else CONT
        self.cat = [] if family == "LR" else CAT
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


def metrics(y, prob):
    p = np.atleast_2d(prob).astype(np.float64)
    positive = y == 1
    a = positive.sum()
    b = len(y) - a
    require(
        a * b > 0 and len(y) == p.shape[1] and np.isfinite(p).all(),
        "Validation failed: a * b > 0 and len(y) == p.shape[1] and np.isfinite(p).all()",
    )
    pred = p >= 0.5
    tp = pred[:, positive].sum(1)
    tn = (~pred[:, ~positive]).sum(1)
    sen = tp / a
    spe = tn / b
    auc = (
        rankdata(p, axis=1, method="average")[:, positive].sum(1) - a * (a + 1) / 2
    ) / (a * b)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum((np.abs(((p - y) * (bins == j)).mean(axis=1)) for j in range(10)))
    return pd.DataFrame(
        dict(
            AUROC=auc,
            BACC=(sen + spe) / 2,
            SEN=sen,
            SPE=spe,
            ACC=(tp + tn) / len(y),
            F1=2 * tp / (a + tp + b - tn),
            Brier=((p - y) ** 2).mean(1),
            ECE=ece,
        )
    )


def test_masks(n, f):
    codes = {"Full": np.zeros((1, n), dtype=np.uint8)}
    for k in (1, 2, 3):
        group = []
        for r in range(1, REPEATS + 1):
            rng = np.random.default_rng(SEED + 100000 * f + 1000 * k + r)
            choice = np.array([rng.choice(8, size=k, replace=False) for _ in range(n)])
            group.append((1 << choice).sum(axis=1).astype(np.uint8))
        codes[f"Random{k}"] = np.stack(group)
    codes["APOE4"] = np.full((1, n), 1 << FULL.index("APOE4"), dtype=np.uint8)
    if 8 in EXTRA:
        for sub in (["CDRSB", "MMSCORE"], ["MMSCORE", "FAQTOTAL"]):
            bit = sum((1 << FULL.index(c) for c in sub))
            codes["+".join(sub)] = np.full((1, n), bit, dtype=np.uint8)
    return codes


def splitkey(m):
    a = m[["task", "outer", "RID", "inner_validation_fold"]].sort_values(
        ["task", "outer", "RID"]
    )
    return hashlib.sha256(
        a.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()


def locate(stem):
    for folder in (
        RAW,
        RAW.parent,
        BASE,
        BASE.parent,
        BASE.parent / "data",
        BASE / "data",
    ):
        for fname in (stem + ".csv", stem + "(1).csv", stem + " (1).csv"):
            if (folder / fname).is_file():
                return folder / fname
    raise FileNotFoundError(
        "Check the input files, dependencies and settings for this stage."
    )


def reconstruct():
    ad = pd.read_csv(locate("ADNIMERGE"), low_memory=False)
    vc = "VISCODE2" if "VISCODE2" in ad else "VISCODE"
    base = ad[ad[vc].eq("bl")].set_index("RID")
    require(base.index.is_unique, "Validation failed: base.index.is_unique")
    labels = {"CN": "CN", "EMCI": "MCI", "LMCI": "MCI", "AD": "AD"}
    x = base.loc[
        base.DX_bl.isin(labels),
        ["PTID", "ORIGPROT", "DX_bl", "AGE", "PTGENDER", "APOE4", "FAQ"],
    ].copy()
    x["DIAGNOSIS"] = x.DX_bl.map(labels)
    x["GENDER"] = x.PTGENDER.where(x.PTGENDER.isin(["Male", "Female"]))
    x["AGE"] = x.AGE.where(x.AGE.gt(0))
    x["APOE4"] = x.APOE4.where(x.APOE4.isin([0, 1, 2]))
    require(
        len(x) == 2066 and x.index.notna().all() and (x.PTID.nunique() == 2066),
        "Validation failed: len(x) == 2066 and x.index.notna().all() and (x.PTID.nunique() == 2066)",
    )
    spec = {
        "CDR": ("sc", ["CDRSB"]),
        "FAQ": ("bl", ["FAQTOTAL"]),
        "MMSE": ("sc", ["MMSCORE"]),
        "VITALS": ("sc", ["VSHEIGHT", "VSHTUNIT", "VSWEIGHT", "VSWTUNIT", "VSPULSE"]),
    }
    cols = ["RID"] + [
        t + "__" + k
        for t, (_, cs) in spec.items()
        for k in ["PHASE", "PTID", "VISCODE2"] + cs
    ]
    wide = pd.read_csv(
        locate("clinical_longitudinal_wide"), usecols=cols, low_memory=False
    )
    for t, (visit, cs) in spec.items():
        pref = t + "__"
        src = wide.loc[
            wide[pref + "VISCODE2"].eq(visit) & wide.RID.isin(x.index),
            ["RID"] + [pref + k for k in ["PHASE", "PTID"] + cs],
        ].copy()
        src.columns = ["RID", "PHASE", "PTID"] + cs
        src = src.set_index("RID")
        require(src.index.is_unique, "Validation failed: src.index.is_unique")
        require(
            src.PTID.eq(x.loc[src.index, "PTID"]).all()
            and src.PHASE.eq(x.loc[src.index, "ORIGPROT"]).all(),
            "Validation failed: src.PTID.eq(x.loc[src.index, 'PTID']).all() and src.PHASE.eq(x.loc[src.index, 'ORIGPROT']).all()",
        )
        x = x.join(src[cs], how="left", validate="one_to_one")
        if t == "FAQ":
            ix = ~x.index.isin(src.index) & x.FAQ.between(0, 30)
            x.loc[ix, "FAQTOTAL"] = x.loc[ix, "FAQ"]
    for k, hi in zip(COG, [18, 30, 30]):
        x[k] = x[k].where(x[k].between(0, hi))
    w = x.VSWEIGHT.where(x.VSWEIGHT.gt(0)) * x.VSWTUNIT.map({1: 0.45359237, 2: 1.0})
    height = x.VSHEIGHT.where(x.VSHEIGHT.gt(0)) * x.VSHTUNIT.map({1: 0.0254, 2: 0.01})
    x["BMI"] = w / height**2
    x["PULSE"] = x.VSPULSE.where(x.VSPULSE.gt(0))
    miss = x[FULL].isna().any(axis=1)
    return x


def rebuild_excluded(complete):
    x = reconstruct()
    miss = x[FULL].isna().any(axis=1)
    old = complete.set_index("RID")
    require(
        set(x.index[~miss]) == set(old.index) and miss.sum() == 164,
        "Validation failed: set(x.index[~miss]) == set(old.index) and miss.sum() == 164",
    )
    for k in (
        ["DIAGNOSIS"]
        + [c for c in FULL if c != "BMI"]
        + (["PTID"] if "PTID" in old else [])
    ):
        require(
            x.loc[old.index, k].eq(old[k]).all(),
            "Validation failed: x.loc[old.index, k].eq(old[k]).all()",
        )
    bmi_diff = int(
        (~np.isclose(x.loc[old.index, "BMI"], old.BMI, atol=0.01, rtol=0)).sum()
    )
    e = x.loc[miss].reset_index()
    require(
        not set(e.RID) & set(old.index)
        and e.DIAGNOSIS.value_counts().to_dict() == {"CN": 36, "MCI": 104, "AD": 24},
        "Validation failed: not set(e.RID) & set(old.index) and e.DIAGNOSIS.value_counts().to_dict() == {'CN': 36, 'MCI': 104, 'AD': 24}",
    )
    require(
        e[FULL].isna().sum().tolist() == [4, 0, 24, 0, 5, 2, 0, 141],
        "Validation failed: e[FULL].isna().sum().tolist() == [4, 0, 24, 0, 5, 2, 0, 141]",
    )
    e["height_review"] = e.VSHEIGHT.eq(171) & e.VSHTUNIT.eq(1) | e.VSHEIGHT.eq(
        102
    ) & e.VSHTUNIT.eq(2)
    print("e.height_review.sum()=", e.height_review.sum(), "bmi_diff=", bmi_diff)
    return (e, bmi_diff)
