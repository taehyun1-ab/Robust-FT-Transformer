"""Check computed fold means and sample SDs against a separate reference report."""

import argparse
import pandas as pd
from src.tables import summarize, keys, plain, masked

p = argparse.ArgumentParser()
p.add_argument("reference")
p.add_argument("computed")
a = p.parse_args()
ref = pd.read_csv(a.reference, float_precision="round_trip")
rows = pd.read_csv(a.computed, float_precision="round_trip")


def select(df):
    return df[df.model.isin(plain + masked + ["LR3"])]


result = summarize(select(rows)).set_index(keys).sort_index()
expected = select(ref).set_index(keys).sort_index()[result.columns]
if len(expected) != 75 or expected.index.has_duplicates:
    raise ValueError("Expected 27 complete and 48 masked groups; verify input report")
pd.testing.assert_frame_equal(result, expected, atol=1e-10, rtol=0, check_dtype=False)
print("Weighted fold aggregates match the supplied reference.")
