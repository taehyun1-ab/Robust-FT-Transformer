# Robust Classification of Cognitive Status with Missing Clinical Features

This research code accompanies the second revision. It compares three binary clinical tasks in ADNI. It is a reconstruction from the archived analysis cells. Full CUDA retraining and numerical equivalence of the entire workflow remain unverified.

## Run a small example first

Use Python 3.12 from the project root. No ADNI access, GPU, credentials or pretrained models are needed for this example.

```bash
python -m pip install -r requirements.txt
python run_demo.py
```

The example generates 100 fictional records per diagnosis (CN, MCI and AD) from invented overlapping distributions. It refreshes [the sample CSV](examples/synthetic.csv) and writes 99 aggregate rows to `.synthetic/metrics.csv`. No patient data were used to construct the example. The first group in each task name is the positive class.

The example reuses the study model classes, training functions and scoring code. It runs all three tasks with five outer folds, fixed small models, eight neural epochs, five random-mask repetitions and a fixed 0.2 masking probability during masked training. Each task has nine complete-input results including LR3, plus six simulated conditions for each of four masked models. It skips tuning, clinical inference and figures. Its scores are for testing only.

## Reproduce the study

Read [the source audit](docs/AUDIT.md) before using the study pipeline. The historical split check needs the locally held, ordered complete-case file. The two raw input tables alone establish a candidate cohort but do not establish historical row order or every historical BMI value.

## Layout and environment

- `src/` contains cohort preparation, model classes, training helpers, experiment-specific fitting and inference, statistics, plots and table aggregation.
- `scripts/` supplies ordered entry points. Run each as a module in a fresh process from this directory.
- `configs/analysis_settings.json` records the full nested run. It is a reference, not a mutable override. The source controls the protocol.
- `tests/` uses generated data. [Fold counts](docs/fold_counts.csv) contain only aggregate checks.

The reference run used Python 3.12.11, PyTorch 2.7.1+cu126, CUDA, two CPU threads, NumPy 2.2.6, pandas 3.0.5, scikit-learn 1.9.0, XGBoost 3.0.2 and Optuna 5.0.0. GPU model, driver and some ancillary library versions were not established. Prefer the original compatible environment. For a new Linux environment with Python 3.12.11:

```bash
python -m venv ../r2-env
source ../r2-env/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
python -m tests.cohort_fixture
python -m tests.synthetic
```

The smoke test exercises five inner folds for one outer fold of one task with reduced trials, epochs and repeats. Its scores are for testing only. For Windows use a short writable parent directory to avoid long temporary paths.

## Data access and preparation

Obtain authorized ADNI access through the study's data access process. No ADNI records, trained models, predictions or partition identifiers are distributed. Create a **new private directory outside this repository**, separate from all prior runs. Place authorized copies of `ADNIMERGE.csv`, `clinical_longitudinal_wide.csv` and the historical `dataframe1.csv` there. For the wide input schema see `reconstruct()` in `src/cohort.py` and the synthetic fixture. The upstream export of the wide file is not included. Do not sort, resave or alter the historical file.

The eligible baseline diagnoses are CN, EMCI and LMCI pooled as MCI, and AD. Screening CDR, MMSE and VITALS records and baseline FAQ are linked by participant with identity and phase checks. If the FAQ visit is absent, valid baseline FAQ is used. Height and weight are converted by recorded units before computing kg/m². Continuous features are AGE, CDRSB, FAQTOTAL, MMSCORE, BMI and PULSE. GENDER and APOE4 allele count are categorical. The historical complete-case file is authoritative for BMI. Review reported differences.

```bash
export R2_WORK="$(realpath ../private-r2)"
unset R2_RUN R2_REPORT R2_JOINT R2_MODE
set -e
python -m scripts.00_prepare_data
python -m scripts.01_generate_splits
python -m scripts.verify_splits
```

Without the historical file, stage 00 writes only a private candidate and stops. Expected counts are 2,066 eligible, 1,902 complete (506 CN, 1,009 MCI, 387 AD) and 164 incomplete. Each task keeps source order. The positive classes are AD for AD vs CN and AD vs MCI, and MCI for MCI vs CN. For each task the shuffled stratified five-fold outer split uses seed 17. Inner splits use 17 plus the one-based outer fold on the development subset. In the private partition file, inner fold 0 denotes outer test. The verifier checks coverage, identities, intersections, archived sizes and the historical partition digest.

## Full CUDA workflow

Only run after all input and partition checks pass. Use a fresh workspace for each independent replicate. Training may be expensive. Do not use a previous research output directory as R2_WORK.

```bash
python -m scripts.02_nested_cv
python -m scripts.03_reduced_features
python -m scripts.04_joint_masking
python -m scripts.05_natural_missingness
python -m scripts.06_07_ablation_subgroups
python -m scripts.08_statistical_analysis
python -m scripts.09_generate_figures
python -m scripts.10_generate_tables
```

Stage 02 uses full mode and extras 3 and 6. The historical run also computed unweighted controls. Manuscript tables select the balanced RF and XGB variants. LR3 is a separate weighted logistic baseline with CDRSB, FAQTOTAL and MMSCORE. Restrict interpretation of LR3 to S5. Each inner training partition fits its ordinal encoder and, except for trees, standardization. Optuna maximizes mean complete-input AUROC over five validation folds, then BACC, then earliest trial. See `propose()` for exact ranges. For masked models the first three trials share other parameters and test 0.1, 0.2 and 0.3. Each search uses 15 trials. Neural networks use AdamW, inverse-frequency cross-entropy, 100 epochs maximum and patience 10. Refit on the full outer development set for the median best epoch. The classification threshold is 0.5.

For each simulated condition the same fitted model is reused. Random masks hide exactly one, two or three of eight features per subject, repeated 100 times. Metrics are averaged within fold before reporting the five-fold mean and sample SD. Fixed masks target APOE4 or the two score pairs. Stage 04 runs R8 only. The saved-model checks include the historical LR3 control, which is excluded from the main masking tables. Stage 05 separately tunes by stratified five-fold CV and refits on all eligible complete cases per task. It tests 60, 128 and 140 eligible participants respectively from the overlapping incomplete cohort. It never uses the legacy R7 ensemble.

Paired comparisons use 2,000 stratified bootstrap resamples with seed 20261228. Positive differences favor RobustFT. The direction is reversed for AUROC loss. See `src/statistics.py` for S8 and the analysis-specific resampling implementations in joint, natural and interpret. The figures use exact interventional SHAP (256 subsets, 50 training and 100 test records per fold), last-layer attention, subgroup AUROC, calibration, Brier score and ECE.

## Manuscript map

| Item | Stage | Numerical source or output |
|---|---|---|
| Tables 1, 2 and S1 | 00 | Task counts, descriptive statistics and feature missingness |
| Table 3 | 02, 10 | Complete-input weighted model summaries |
| Table 4 | 02, 10 | Random-1/2/3 and APOE4 means |
| Table 5 and S9 | 05 | Primary estimates and percentile intervals, 05_primary_table and 07_estimates |
| Table 6 and S10 | 06_07 | S9_top3 and Table_S9_numeric in legacy output naming |
| S2 | 02, 10 | Search domains in source and selected parameter summaries |
| S3 | 02, 10 | Matched first three RobustFT trials |
| S4 and S5 | 02, 10 | RobustFT folds and LR3 results |
| S6 | 02, 03 | Five-feature refits compared with newly generated eight-feature folds |
| S7 | 02, 04, 10 | Random, APOE4 and joint masks |
| S8 | 02, 04, 08 | Paired differences and confidence intervals |
| S11 | 06_07 | Table_S10_numeric in legacy output naming |
| Figure 1 | None | Conceptual architecture schematic, no drawing source located |
| Figures 2–5 | 02, 06_07, 09 | SHAP, attention, subgroup estimates and calibration |

Tables are analysis-ready CSVs, not typeset replicas. To select among repeated reports set R2_RUN to the run directory name, R2_REPORT to the chosen nested report directory and R2_JOINT to the R8 ZIP path. Use one subgroup run per workspace. Keep all generated files private, including archives. See [validation instructions](docs/AUDIT.md).

## Citation

*Robust Classification of Cognitive Status with Missing Clinical Features*. Biomedicines, second revision manuscript. Publication details and DOI pending.
