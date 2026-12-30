# Source selection and verification

The reference documents are the second revision of *Robust Classification of Cognitive Status with Missing Clinical Features* and its ver9 supplement. The study code was organized from the seven nonempty code cells in `nested_cross_validation.ipynb`. Cell numbers below are one-based in file order. This release builds on the earlier source export, checked against the current notebook source. No notebook output is needed.

| Cell | Selected implementation | Scope |
|---|---|---|
| 1 | cohort, models, training, nested | Nested search, complete inputs, LR3, balanced controls, random and APOE4 masks |
| 2 | joint | Joint CDRSB + MMSCORE and MMSCORE + FAQTOTAL only |
| 3 | natural, cohort | Raw linkage, stratified five-fold selection, full development refit and 164 incomplete participants |
| 4 | reduced | Exclude the three clinical scores and retune on matching folds |
| 5 | statistics | Paired comparisons, including joint masks |
| 6 | interpret | Single-feature ablation and subgroup intervals |
| 7 | figures | Exact SHAP, attention, subgroup and calibration panels |

The older subgroup notebook, exploratory decision-curve notebook and first revision analyses were excluded. Education analyses and the R7 ensemble are outside the release. No separate public Python counterpart was located in the inspected tree. The independent Table 4/S7A formatting cell was unavailable. Stage 10 derives the values from saved fold aggregates. The original Table S6 embedded baseline scores and Table S8 used draft values for checking. These are replaced by fresh fold inputs and a separate comparison command. No performance values are used to train models or populate tables.

## Protocol distinctions

- Cell 1 currently specifies full mode, extras 3 and 6, seed 17, five outer and five inner folds, 15 trials, a 0.1/0.2/0.3 masking grid and 100 repetitions. The archived full configuration includes unweighted controls in addition to the balanced models. The manuscript reporting stages select the balanced trees. The three-score logistic model is a separate clinical baseline.
- Cell 2 offered both experiments 7 and 8. This release removes ensemble evaluation and selects only experiment 8. Cell 3 performs Section 3.3 independently. The training seed is 17 and the bootstrap seed is 20261228. The statistical analyses use 2,000 resamples.
- The paper describes baseline linkage. The code specifically links screening CDR, MMSE and VITALS to baseline ADNIMERGE and FAQ. This visit detail should be explicit in the manuscript. The source preserves original complete-case BMI and logs discrepancies above 0.01. Confirm the origin of the ordered development file before claiming exact reconstruction.
- The source for creating the wide clinical export from individual ADNI tables and the definitive original ordered complete-case file builder were not located. The reconstruction routine starts with the two documented exports and produces a candidate only. It cannot infer historical order. Figure 1 is a conceptual drawing without an identified generator.
- The 300-row example is a separate demonstration. The test fixtures with study-sized synthetic populations exercise strict shape and split checks. Neither is a clinical dataset.

## Checks and independent comparison

Run both synthetic tests listed in the README. The cohort fixture covers source visits, fallback FAQ, BMI unit conversion, missingness and private split export. The second test checks all 15 outer and 75 inner splits against aggregate counts, validates feature mask sizes, compares bootstrap implementations, and fits nine variants in a reduced one-task, one-outer-fold search. All test records are generated afresh.

For authorized replication, keep all inputs and outputs outside the repository. Run the split verifier before training. It compares the regenerated map to the local export and a single historical digest over sorted task, fold and participant assignments. An order mismatch should be investigated, never silently corrected. The public CSV contains only sizes and overlap counts.

After stage 02, set REFERENCE and NEW_REPORT to the archived and new nested report directories respectively. Run:

```bash
python -m scripts.compare_aggregates "$REFERENCE/04_outer_summary.csv" "$NEW_REPORT/03_outer_folds.csv"
```

Compare search settings, selected parameters, inner validation scores, refit durations and fold estimates before reviewing rounded tables. Check 12 full-development refits, 162 paired S8 contrasts and 24 S11 subgroup rows. The synthetic tests do not establish equivalent ADNI performance. No full clinical training, private partition lookup, clinical checkpoint replay or complete figure regeneration was performed for this release.
