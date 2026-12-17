#!/usr/bin/env bash
# Run from the repository root in an activated Python environment.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d database ]]; then
    echo 'Missing local database/ directory. See README.md for ADNI inputs.' >&2
    exit 1
fi
if [[ -e outputs || -L outputs ]]; then
    echo 'Refusing to overwrite outputs/. Use a clean checkout or move it aside first.' >&2
    exit 1
fi
if [[ ! -x .venv-audit/bin/python ]]; then
    echo 'Create the Python 3.13 audit environment first. See README.md.' >&2
    exit 1
fi
umask 077
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mplconfig"
audit=outputs/ADNI_Cohort_Audit_20261106
project=outputs/FBP_ADNI4_Project_v01
python scripts/cohort_audit.py --input database --output "$audit"
python scripts/cohort_audit.py --input database --output "$audit/registry_date_sensitivity" --diagnosis-date-policy registry
python scripts/verify_and_report.py
python scripts/prepare_fbp_adni4.py
python scripts/run_m0.py --data "$project/restricted/model_matrix_293.csv" \
    --folds "$project/restricted/fixed_outer_folds.csv" --plan "$project/analysis_plan_v01.json" \
    --output outputs/M0_Demographics_v01
for stage in m1 m2 m3 regional_pet m4; do
    if [[ "$stage" == regional_pet ]]; then python scripts/prepare_regional_pet.py; fi
    python "scripts/run_${stage}.py"
    if [[ -f "scripts/verify_${stage}.py" ]]; then python "scripts/verify_${stage}.py"; fi
    python "scripts/report_${stage}.py"
done
.venv-audit/bin/python scripts/stability.py
python scripts/check_results.py --compare
