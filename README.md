# Plasma biomarkers and amyloid PET in ADNI4

**Does amyloid PET add information beyond a four-marker plasma panel when distinguishing normal cognition from mild cognitive impairment?**

We compared seven models on the same 293 participants using the same held-out folds. Adding global florbetapir PET to plasma and demographics changed ROC AUC from **0.745 to 0.741**. Regional PET reached **0.751** on the original folds, but the small gain disappeared when we changed the splits.

![Regional fusion improved AUC by 0.0051 on the original folds. Mean changes were −0.0079 over ten stratified reshuffles and −0.0123 over five site-grouped partitions.](results/stability.svg)

[Model metrics](results/metrics.csv) · [Paired AUC differences](results/paired_auc.csv) · [All 48 stability runs](results/stability.csv) · [Reproduction guide](#reproduce-the-analysis)

## What the comparison measures

The endpoint is **cross-sectional cognitive status** in a matched ADNI4 sample. Of 308 eligible plasma–PET pairs, 293 had complete predictors, with 190 cognitively normal (CN) participants and 103 with mild cognitive impairment (MCI). MCI is the positive class. The study does not establish Alzheimer’s pathology or predict future conversion.

Every model includes age, sex and years of education. Plasma features are p-tau217, Aβ42/Aβ40, NfL and GFAP measured on the Fujirebio platform. PET inputs are standardized uptake value ratios (SUVRs) from Berkeley tables. The models use tabular features throughout.

| Model | Additional inputs | Estimator | ROC AUC | Balanced accuracy | Brier score ↓ |
| --- | --- | --- | ---: | ---: | ---: |
| M0 | None | Logistic | 0.601 | 0.517 | 0.220 |
| M1 | Plasma | Logistic | 0.745 | 0.699 | 0.182 |
| M2 | Global PET | Logistic | 0.687 | 0.632 | 0.202 |
| M3 | Plasma + global PET | Logistic | 0.741 | 0.699 | 0.184 |
| M2R | Four PET regions | Logistic | 0.695 | 0.622 | 0.202 |
| M3R | Plasma + four PET regions | Logistic | 0.751 | 0.689 | 0.183 |
| M4 | Plasma | PyTorch MLP | 0.737 | 0.676 | 0.181 |

Metrics pool out-of-fold predictions. Balanced accuracy uses a fixed 0.5 probability threshold. A lower Brier score indicates smaller squared probability errors.

### How much does PET add?

- **Primary comparison, M3 − M1.** Adding global PET changed AUC by −0.0043 (conditional 95% interval −0.0146 to +0.0056).
- **Exploratory comparison, M3R − M1.** Replacing global PET with four regional summaries gave a change of +0.0051 versus plasma (−0.0094 to +0.0207). This analysis followed the global PET result.
- **Nonlinear baseline, M4 − M1.** The plasma MLP changed AUC by −0.0088 (−0.0351 to +0.0174). Its Brier score was slightly lower.

The intervals use 2,000 paired, class-stratified bootstrap samples of fixed out-of-fold predictions. They omit variability from retraining and repartitioning. The figure addresses the latter separately under the original regularization grid. With a wider grid, regional fusion improved AUC on 1 of 10 reshuffles and 2 of 5 site-grouped partitions. These runs reuse participants and cannot establish external validity.

## Analysis design

1. [Match visits](scripts/cohort_audit.py) before examining labels. Choose the closest eligible blood–PET pair within 365 days, require a diagnosis within 90 days of the blood visit and exclude observed diagnostic conflicts. The primary analysis uses ADNI4 florbetapir (FBP) pairs that passed PET quality control.
2. [Freeze the cohort and folds](scripts/prepare_fbp_adni4.py). Use one row per participant, five stratified outer folds and three inner folds. Fit transformations within training folds. Log₂-transform plasma concentrations and the ratio, then standardize continuous predictors.
3. Compare [demographics](scripts/run_m0.py), [plasma](scripts/run_m1.py), [PET](scripts/run_m2.py) and [early fusion](scripts/run_m3.py) with L2 logistic regression. Choose C from 0.1, 1 and 10 by inner-fold AUC.
4. [Aggregate 20 cortical regions](scripts/prepare_regional_pet.py) by volume into frontal, cingulate, parietal and lateral temporal SUVRs. [Refit the PET models](scripts/run_regional_pet.py) on the same splits. Separately, the [MLP](scripts/run_m4.py) encodes four plasma inputs into eight features before adding demographics, with early stopping inside the training data.
5. [Stress-test the comparison](scripts/stability.py) with new splits, alternate regularization, marker ablations, 20 individual cortical features and plasma–PET interaction terms. Site grouping applies to the outer folds only.

**Scope.** Complete-case selection and PET availability limit generalization. The plasma exam date is a proxy for the sample date. The original reports record each stage of the project and contain snapshot-specific commentary in Chinese. This is an internal research evaluation with no independent validation cohort or clinical deployment model.

## Reproduce the analysis

### Check the published numbers without ADNI access

From the repository root, the following commands use only the Python standard library. The first checks the aggregate tables and figure for consistency. The second regenerates the figure.

```bash
python3 scripts/check_results.py
python3 scripts/check_results.py --render
```

### Rerun with authorized local data

Obtain access through [ADNI](https://adni.loni.usc.edu/). See [the input checklist](DATA.md) for the original table names and snapshot assumptions. Place the inputs in a local `database/` directory, or symlink that directory to an existing approved copy.

```bash
python3.13 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

The main models use Python 3.12 and scikit-learn 1.9.1. The stability audit uses a [separate Python 3.13 environment](requirements-audit.txt) with scikit-learn 1.7.2 to reproduce the original split behavior. Running both stages under the main environment changed some stability estimates in testing.

The [runner](reproduce.sh) writes to a fresh `outputs/` directory and stops if one already exists. It builds both diagnosis-date audits, prepares the fixed folds, trains the models, checks the predictions and generates local HTML reports. The final step writes `outputs/ADNI4_stability.csv`. The runner compares this file against the published estimates with an absolute tolerance of 1e−8. The committed `results/` tables remain unchanged.

## Data and acknowledgments

Data used in this analysis came from the [Alzheimer’s Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/). We thank the participants, study partners and investigators who collected and shared the data. ADNI investigators contributed to study design and data collection. The analysis and interpretation here are independent.

This repository contains code and aggregate results. Source tables, scans, identifiers, participant-level predictions, split assignments and trained checkpoints stay local. See the [ADNI Data Use Agreement](https://adni.loni.usc.edu/wp-content/themes/adni_2023/documents/ADNI_Data_Use_Agreement.pdf).
