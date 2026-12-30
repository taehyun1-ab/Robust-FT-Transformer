"""Build a synthetic wide input with known exclusions, units and visit codes."""

import os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import runpy


def run(folder):
    os.environ["R2_WORK"] = folder
    from src import cohort as c

    base = Path(folder)
    n = 2066
    rid = np.arange(90000, 90000 + n)
    labels = np.repeat(
        ["CN", "EMCI", "AD", "CN", "LMCI", "AD"], [506, 1009, 387, 36, 104, 24]
    )
    ad = pd.DataFrame(
        dict(
            RID=rid,
            PTID=["S" + str(i) for i in rid],
            ORIGPROT="TEST",
            DX_bl=labels,
            AGE=70.0,
            PTGENDER=np.where(rid % 2, "Male", "Female"),
            APOE4=1.0,
            FAQ=5.0,
            VISCODE2="bl",
        )
    )
    wide = pd.DataFrame(dict(RID=rid))
    for key, fields in {
        "CDR": {"CDRSB": 1.0},
        "FAQ": {"FAQTOTAL": 5.0},
        "MMSE": {"MMSCORE": 26.0},
        "VITALS": {
            "VSHEIGHT": 170.0,
            "VSHTUNIT": 2,
            "VSWEIGHT": 70.0,
            "VSWTUNIT": 2,
            "VSPULSE": 70.0,
        },
    }.items():
        for k, v in dict(
            PHASE="TEST",
            PTID=ad.PTID,
            VISCODE2="bl" if key == "FAQ" else "sc",
            **fields,
        ).items():
            wide[key + "__" + k] = v
    ad.loc[1902:2042, "APOE4"] = np.nan
    ad.loc[1902:1905, "AGE"] = np.nan
    wide.loc[2042:2065, "FAQ__FAQTOTAL"] = np.nan
    wide.loc[1902:1906, "VITALS__VSHEIGHT"] = np.nan
    wide.loc[1902:1903, "VITALS__VSPULSE"] = np.nan
    wide.loc[0, "FAQ__VISCODE2"] = "other"
    ad.to_csv(base / "ADNIMERGE.csv", index=False)
    wide.to_csv(base / "clinical_longitudinal_wide.csv", index=False)
    x = c.reconstruct()
    assert x.iloc[0].FAQTOTAL == 5 and np.isclose(x.iloc[0].BMI, 70 / 1.7**2)
    x.iloc[:1902].to_csv(c.DATA)
    runpy.run_module("scripts.00_prepare_data", run_name="__main__")
    runpy.run_module("scripts.01_generate_splits", run_name="__main__")
    assert (base / "partitions/splits.csv").is_file()
    print("Synthetic cohort and partition export passed.")


if __name__ == "__main__":
    os.environ["SYNTHETIC_TEST"] = "1"
    tmp = Path(__file__).resolve().parents[1] / ".synthetic"
    tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as temp:
        run(temp)
