# Local input checklist

The scripts reproduce the 5 November 2026 ADNI table snapshot used for this project. Access is managed independently by [ADNI](https://adni.loni.usc.edu/). Keep the source files and generated outputs in an approved location.

## Files

Place one CSV per prefix directly under `database/`. Preserve the original headers, row order and export suffixes. The audit compares multiple PET routes before the models use the FBP subset.

| Source | CSV filename prefixes |
| --- | --- |
| Plasma measurements | `UPENN_PLASMA_FUJIREBIO_QUANTERIX_` |
| Diagnosis, participant details and visits | `DXSUM_`, `PTDEMOG_`, `REGISTRY_` |
| Amyloid and FDG summaries | `UCBERKELEY_AMY_6MM_`, `UCBERKELEYFDG_8mm_` |
| PET quality control | `PETQC_`, `PETC3_` |
| Acquisition metadata | `PETMETA_ADNI1_`, `PETMETA_ADNIGO2_`, `PETMETA3_` |

The regional preparation step also records the checksum of `ADNI_UCBerkeley_AmyloidPET_Methods_v3_2025-06-30.pdf`. Keep that file in the same directory. The original inventory included the data dictionary and the FDG and plasma methods PDFs for reference.

No scans are needed to train the tabular models. After a full run, `.venv-audit/bin/python scripts/stability.py --images` optionally checks the original AV45 ZIP layout and then reruns the stability audit. This optional check expects the study’s specific archive structure and slice counts.

## Snapshot checks

- The pipeline checks cohort sizes, class counts, source rows, participant separation and fold membership. A later ADNI release may trigger these checks. Review changes in data definitions and cohort selection before adapting the analysis.
- The original main runs used Python 3.12 with the [pinned dependencies](requirements.txt). The later stability table used Python 3.13, NumPy 2.3.3, pandas 2.3.2, SciPy 1.16.2 and scikit-learn 1.7.2. Grouped splits and optimization may vary across package versions. To repeat just this step after fitting, run `.venv-audit/bin/python scripts/stability.py` followed by `python scripts/check_results.py --compare`. The [audit script](scripts/stability.py) documents the split keys and model abbreviations.
- Within `outputs/`, open the HTML reports in each stage directory to review model comparisons and sensitivity analyses. Keep the entire directory local, including the `restricted/` subdirectories. Some reports include narrative text written for this particular snapshot.
- The three public CSVs contain one row per model, model comparison or validation run. Never replace these tables with participant-level predictions or source exports.
