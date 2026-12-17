"""Reproducible ADNI blood/PET feasibility audit. No model fitting or imputation."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import platform

import numpy as np
import pandas as pd


FEATURES = ['pT217_F', 'AB42_F', 'AB40_F', 'AB42_AB40_F', 'pT217_AB42_F',
            'NfL_Q', 'GFAP_Q', 'NfL_F', 'GFAP_F']
RULES = {
    'analysis_date': '2026-11-06',
    'blood_eligibility': 'Valid RID and EXAMDATE, positive pT217_F, BLD/EDT sample',
    'missing_values': 'Nonpositive biomarker values become missing. No imputation. Platforms remain separate.',
    'blood_date': 'Plasma EXAMDATE, provisionally treated as sample-associated date. Collection date cross-check remains pending.',
    'pet_dates': 'FDG EXAMDATE, amyloid SCANDATE. Never use processing/upload dates.',
    'fdg_feature': 'MEAN(MetaROI) / MEAN(Top50PonsVermis)',
    'fdg_strict_qc': 'Exact RID+scan-date match. At least one PASS=1/SCANQLTY=1, no failed or unknown records that date. Scan-level evidence only; FDG ROI table lacks series ID.',
    'fdg_review_qc': 'At least one exact-date passing series. Mixed pass/fail dates retained only in the review sensitivity route.',
    'amyloid_qc': 'qc_flag=2 only. FBP, FBB and NAV analyzed separately. Partial pass excluded for regional-feature compatibility.',
    'pair_selection': 'Within each tracer/QC route, enumerate eligible blood/PET combinations, sort by absolute date gap, earlier blood date, earlier PET date, source row. Select one pair per RID BEFORE inspecting diagnosis. No rescue with a farther pair after label exclusion.',
    'windows_days': [365, 180],
    'diagnosis': 'Closest DXSUM EXAMDATE to blood date, at most 90 days, DIAGNOSIS 1/2/3, HAS_QC_ERROR != 1. Equal-distance conflicting labels are ambiguous. Nearest dementia is excluded, never replaced by farther CN/MCI.',
    'stability': 'Exclude any observed conflicting/ambiguous diagnosis between blood/PET dates and the selected label date, inclusive. Lack of observed change does not prove clinical stability.',
    'diagnosis_sensitivity': 'Additionally require nearest PET diagnosis within 90 days, same label, and no conflicting diagnosis in the expanded interval. Also tabulate blood label window <=30 days.',
    'tie_rules': 'Equal-distance same-label diagnosis chooses earlier date; same-date same-label duplicate DXSUM rows collapse. Amyloid images on same RID/date/tracer choose QC-passing lowest numeric LONIUID then source row.',
    'registry': 'Join RID+PHASE+VISCODE, only a unique dated REGISTRY visit with no explicit QC error. Never match rounded VISCODE2 alone. Fill missing diagnosis dates; retain observed dates in primary analysis and compare registry-preferred dates in a separate sensitivity run.',
    'demographics': 'Sex and birth month require unique valid values across PTDEMOG records. Conflicting birth months yield missing age. Age approximated using the 15th of birth month. Education uses latest dated valid record on/before blood date, no future fill; conflicting same-day education yields missing.',
    'limits': 'Dates and sample sizes remain provisional for exact specimen/series linkage. No images downloaded or visually checked. No model training or clinical cutoffs applied.'
}


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d')


def load_table(root, prefix):
    matches = list(root.glob(prefix + '*.csv'))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {prefix} CSV, found {len(matches)}')
    table = pd.read_csv(matches[0], low_memory=False)
    table['source_row'] = np.arange(2, len(table) + 2)
    table['source_file'] = matches[0].name
    return table


def nearest_diagnosis(records, target):
    if records is None or len(records) == 0:
        return {'label': np.nan, 'date': pd.NaT, 'gap': np.nan, 'status': 'no_valid_diagnosis', 'source_rows': '', 'date_source': ''}
    distances = (records.dx_date - target).abs().dt.days
    near = records.loc[distances.eq(distances.min())].sort_values('dx_date')
    labels = set(near.dx_label.dropna())
    ambiguous = near.dx_ambiguous.any() or len(labels) != 1
    return {'label': np.nan if ambiguous else next(iter(labels)),
            'date': near.iloc[0].dx_date, 'gap': int(distances.min()),
            'status': 'ambiguous_nearest_diagnosis' if ambiguous else 'matched',
            'source_rows': near.iloc[0].dx_source_rows, 'date_source': near.iloc[0].dx_date_sources}


def has_conflict(records, start, end, label):
    if records is None or pd.isna(label):
        return False
    interval = records[records.dx_date.between(start, end)]
    return bool((interval.dx_ambiguous | interval.dx_label.ne(label)).any())


def main(root, out, date_policy='observed'):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'restricted').mkdir(exist_ok=True)
    (out / 'rules.json').write_text(json.dumps({**RULES, 'diagnosis_date_policy': date_policy}, ensure_ascii=False, indent=2))
    inventory = []
    for path in sorted(root.iterdir()):
        if path.suffix.lower() not in ['.csv', '.pdf']:
            continue
        item = {'file': path.name, 'bytes': path.stat().st_size,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        if path.suffix.lower() == '.csv':
            data = pd.read_csv(path, low_memory=False)
            item.update(rows=len(data), columns=len(data.columns),
                        subjects=data.RID.nunique() if 'RID' in data else np.nan)
        inventory.append(item)
    save_csv(pd.DataFrame(inventory), out / 'file_inventory.csv')

    blood_raw = load_table(root, 'UPENN_PLASMA_FUJIREBIO')
    blood = blood_raw.rename(columns={'EXAMDATE': 'blood_date', 'PHASE': 'blood_phase',
                                     'VISCODE': 'blood_visit', 'VISCODE2': 'blood_visit2',
                                     'source_row': 'blood_source_row', 'source_file': 'blood_source_file'})
    blood['blood_date'] = pd.to_datetime(blood.blood_date, errors='coerce')
    invalid_values = []
    for column in FEATURES:
        values = pd.to_numeric(blood[column], errors='coerce')
        invalid_values.append({'feature': column, 'rows': len(blood),
                               'sentinel_or_nonpositive': int(values.le(0).sum()),
                               'missing_or_nonnumeric': int(values.isna().sum()),
                               'positive_observed': int(values.gt(0).sum())})
        blood[column] = values.where(values.gt(0))
    save_csv(pd.DataFrame(invalid_values), out / 'blood_value_audit.csv')
    assert not blood.duplicated(['RID', 'blood_date']).any(), 'Resolve duplicate blood rows explicitly'
    blood = blood[blood.RID.notna() & blood.blood_date.notna() & blood.pT217_F.notna()
                  & blood.Primary.eq('BLD') & blood.Additive.eq('EDT')].copy()
    assert blood.PTID.str.extract(r'_S_(\d+)$')[0].astype(int).eq(blood.RID).all()
    blood['batch3_comment'] = blood.Comment.fillna('').str.contains('Batch 3', regex=False)
    blood['AB42_AB40_calculated'] = blood.AB42_F / blood.AB40_F
    ratio_diff = (blood.AB42_AB40_calculated - blood.AB42_AB40_F).abs()

    registry = load_table(root, 'REGISTRY_')
    registry['registry_date'] = pd.to_datetime(registry.EXAMDATE, errors='coerce')
    registry = registry[registry.HAS_QC_ERROR.ne(1)]
    visit_keys = ['RID', 'PHASE', 'VISCODE']
    visits = registry.groupby(visit_keys).agg(
        registry_date=('registry_date', 'first'), registry_date_count=('registry_date', 'nunique'),
        registry_source_rows=('source_row', lambda s: '|'.join(map(str, sorted(s))))).reset_index()
    visits.loc[visits.registry_date_count.ne(1), 'registry_date'] = pd.NaT
    blood = blood.merge(visits.rename(columns={'PHASE': 'blood_phase', 'VISCODE': 'blood_visit',
                        'registry_date': 'blood_registry_date', 'registry_source_rows': 'blood_registry_source_rows'}),
                        on=['RID', 'blood_phase', 'blood_visit'], how='left', validate='many_to_one')
    blood['blood_minus_registry_days'] = (blood.blood_date - blood.blood_registry_date).dt.days

    demog = load_table(root, 'PTDEMOG_')
    demog = demog[demog.HAS_QC_ERROR.ne(1)].copy()
    demog['demo_date'] = pd.to_datetime(demog.VISDATE, errors='coerce')
    demog['birth_month'] = pd.to_datetime(demog.PTDOB, format='%m/%Y', errors='coerce')
    demographics = []
    demo_groups = {rid: g for rid, g in demog.groupby('RID')}
    for row in blood.to_dict('records'):
        g = demo_groups.get(row['RID'], demog.iloc[:0])
        sexes = g.loc[g.PTGENDER.isin([1, 2]), 'PTGENDER'].unique()
        births = g.birth_month.dropna().unique()
        education = g[g.demo_date.le(row['blood_date']) & g.PTEDUCAT.between(0, 20)]
        education = education[education.demo_date.eq(education.demo_date.max())]
        educ_values = education.PTEDUCAT.unique()
        birth = pd.Timestamp(births[0]) + pd.Timedelta(days=14) if len(births) == 1 else pd.NaT
        demographics.append({'blood_source_row': row['blood_source_row'],
            'sex_code': sexes[0] if len(sexes) == 1 else np.nan,
            'age_at_blood_years_approx': (row['blood_date'] - birth).days / 365.25 if pd.notna(birth) else np.nan,
            'birth_month_conflict': len(births) > 1,
            'education_years': educ_values[0] if len(educ_values) == 1 else np.nan,
            'education_source_date': education.demo_date.max(),
            'education_source_rows': '|'.join(map(str, education.source_row)),
            'demographic_source_rows': '|'.join(map(str, g.source_row)),
            'site_from_ptid': str(row['PTID']).split('_')[0]})
    blood = blood.merge(pd.DataFrame(demographics), on='blood_source_row', validate='one_to_one')

    diagnosis_raw = load_table(root, 'DXSUM_')
    diagnosis_raw = diagnosis_raw.merge(visits, on=visit_keys, how='left', validate='many_to_one')
    diagnosis_raw['dx_observed_date'] = pd.to_datetime(diagnosis_raw.EXAMDATE, errors='coerce')
    diagnosis_raw['dx_minus_registry_days'] = (diagnosis_raw.dx_observed_date - diagnosis_raw.registry_date).dt.days
    use_registry = diagnosis_raw.registry_date.notna() & (diagnosis_raw.dx_observed_date.isna() | (date_policy == 'registry'))
    diagnosis_raw['dx_date'] = diagnosis_raw.dx_observed_date.where(~use_registry, diagnosis_raw.registry_date)
    diagnosis_raw['dx_date_source'] = np.where(use_registry, 'REGISTRY_same_phase_visit', 'DXSUM_EXAMDATE')
    save_csv(diagnosis_raw, out / 'restricted' / 'diagnosis_date_audit.csv')
    save_csv(blood, out / 'restricted' / 'blood_demographics_registry_audit.csv')
    diagnosis = diagnosis_raw[diagnosis_raw.dx_date.notna()
                              & diagnosis_raw.DIAGNOSIS.isin([1, 2, 3])
                              & diagnosis_raw.HAS_QC_ERROR.ne(1)].copy()
    diagnosis_dates = diagnosis.groupby(['RID', 'dx_date']).agg(
        dx_label=('DIAGNOSIS', 'first'), dx_label_count=('DIAGNOSIS', 'nunique'),
        dx_source_rows=('source_row', lambda s: '|'.join(map(str, sorted(s)))),
        dx_date_sources=('dx_date_source', lambda s: '|'.join(sorted(set(s)))),
    ).reset_index()
    diagnosis_dates['dx_ambiguous'] = diagnosis_dates.dx_label_count.gt(1)
    diagnosis_groups = {rid: group for rid, group in diagnosis_dates.groupby('RID')}
    save_csv(diagnosis_raw[diagnosis_raw.dx_date.isna()], out / 'restricted' / 'diagnoses_missing_dates.csv')
    save_csv(diagnosis_dates[diagnosis_dates.dx_ambiguous], out / 'restricted' / 'diagnoses_same_date_conflicts.csv')

    fdg_rows = load_table(root, 'UCBERKELEYFDG_')
    fdg_rows['pet_date'] = pd.to_datetime(fdg_rows.EXAMDATE, errors='coerce')
    assert not fdg_rows.duplicated(['RID', 'pet_date', 'ROINAME']).any()
    fdg = fdg_rows.pivot(index=['RID', 'pet_date'], columns='ROINAME', values='MEAN').reset_index()
    fdg['FDG_SUVR'] = fdg.MetaROI / fdg.Top50PonsVermis
    fdg['quant_valid'] = fdg.MetaROI.gt(0) & fdg.Top50PonsVermis.gt(0) & np.isfinite(fdg.FDG_SUVR)
    fdg_provenance = fdg_rows.groupby(['RID', 'pet_date']).agg(
        pet_source_rows=('source_row', lambda s: '|'.join(map(str, sorted(s)))),
        pet_visit=('VISCODE', 'first'), pet_visit2=('VISCODE2', 'first')).reset_index()
    fdg = fdg.merge(fdg_provenance, on=['RID', 'pet_date'], validate='one_to_one')
    fdg['pet_source_file'] = fdg_rows.source_file.iloc[0]
    qc_old = load_table(root, 'PETQC_').rename(columns={'EXAMDATE': 'pet_date', 'PASS': 'qc_pass'})
    qc_new = load_table(root, 'PETC3_').rename(columns={'SCANDATE': 'pet_date', 'SCANQLTY': 'qc_pass'})
    qc = pd.concat([qc_old, qc_new], ignore_index=True)
    qc['pet_date'] = pd.to_datetime(qc.pet_date, errors='coerce')
    qc_summary = qc.groupby(['RID', 'pet_date']).agg(
        qc_records=('qc_pass', 'size'),
        qc_pass_records=('qc_pass', lambda s: int(s.eq(1).sum())),
        qc_fail_records=('qc_pass', lambda s: int(s.eq(0).sum())),
        qc_unknown_records=('qc_pass', lambda s: int((~s.isin([0, 1])).sum())),
        qc_series_ids=('LONIUID', lambda s: '|'.join(sorted(set(s.dropna().astype(str))))),
        qc_sources=('source_file', lambda s: '|'.join(sorted(set(s)))),
    ).reset_index()
    qc_summary['qc_status'] = np.select(
        [qc_summary.qc_pass_records.gt(0) & qc_summary.qc_fail_records.eq(0) & qc_summary.qc_unknown_records.eq(0),
         qc_summary.qc_pass_records.gt(0) & qc_summary.qc_fail_records.gt(0),
         qc_summary.qc_fail_records.gt(0) & qc_summary.qc_pass_records.eq(0)],
        ['pass_only', 'mixed_pass_fail', 'fail_only'], default='unknown')
    fdg = fdg.merge(qc_summary, on=['RID', 'pet_date'], how='left', validate='one_to_one')
    fdg['qc_status'] = fdg.qc_status.fillna('no_exact_date_qc')
    meta_frames = []
    for prefix, datecol, donecol in [('PETMETA_ADNI1_', 'EXAMDATE', 'PMCONDCT'),
                                    ('PETMETA_ADNIGO2_', 'EXAMDATE', 'PMCONDCT'),
                                    ('PETMETA3_', 'SCANDATE', 'DONE')]:
        meta = load_table(root, prefix)
        meta['pet_date'] = pd.to_datetime(meta[datecol], errors='coerce')
        meta['scan_done'] = meta[donecol]
        meta_frames.append(meta[['RID', 'pet_date', 'scan_done', 'source_file']])
    metadata = pd.concat(meta_frames).dropna(subset=['pet_date'])
    meta_summary = metadata.groupby(['RID', 'pet_date']).agg(
        metadata_rows=('scan_done', 'size'),
        metadata_done=('scan_done', lambda s: bool(s.eq(1).any())),
        metadata_not_done=('scan_done', lambda s: bool(s.eq(0).any())),
    ).reset_index()
    fdg = fdg.merge(meta_summary, on=['RID', 'pet_date'], how='left', validate='one_to_one')
    save_csv(fdg, out / 'restricted' / 'fdg_scan_audit.csv')
    save_csv(fdg.groupby('qc_status').agg(scans=('RID', 'size'), subjects=('RID', 'nunique')).reset_index(),
             out / 'fdg_qc_summary.csv')

    amy_raw = load_table(root, 'UCBERKELEY_AMY_')
    amy_raw['pet_date'] = pd.to_datetime(amy_raw.SCANDATE, errors='coerce')
    amy_raw['quant_valid'] = amy_raw.SUMMARY_SUVR.gt(0) & amy_raw.pet_date.notna()
    amy = amy_raw[amy_raw.qc_flag.eq(2) & amy_raw.quant_valid].copy()
    amy['image_id_numeric'] = pd.to_numeric(amy.LONIUID.astype(str).str.replace('I', '', regex=False), errors='coerce')
    amy = amy.sort_values(['RID', 'pet_date', 'TRACER', 'image_id_numeric', 'source_row'])
    amy['same_date_eligible_images'] = amy.groupby(['RID', 'pet_date', 'TRACER']).RID.transform('size')
    amy = amy.drop_duplicates(['RID', 'pet_date', 'TRACER'])
    amy = amy.rename(columns={'source_row': 'pet_source_rows', 'source_file': 'pet_source_file',
                              'VISCODE': 'pet_visit', 'VISCODE2': 'pet_visit2', 'SITEID': 'pet_site'})
    amy['qc_status'] = 'pipeline_full_pass'
    amy['PTID_pet'] = amy.PTID
    amy = amy[['RID', 'PTID_pet', 'pet_date', 'TRACER', 'LONIUID', 'qc_flag', 'qc_status',
               'SUMMARY_SUVR', 'CENTILOIDS', 'same_date_eligible_images', 'pet_source_rows',
               'pet_source_file', 'pet_visit', 'pet_visit2', 'pet_site']]
    save_csv(amy_raw.groupby(['TRACER', 'qc_flag']).agg(scans=('RID', 'size'), subjects=('RID', 'nunique')).reset_index(),
             out / 'amyloid_qc_summary.csv')

    routes = [('FDG_strict', fdg, fdg.quant_valid & fdg.qc_status.eq('pass_only')),
              ('FDG_any_pass_review', fdg, fdg.quant_valid & fdg.qc_pass_records.gt(0))]
    for tracer in ['FBP', 'FBB', 'NAV']:
        raw_scans = amy_raw[amy_raw.TRACER.eq(tracer)]
        good_scans = amy[amy.TRACER.eq(tracer)].copy()
        routes.append(('AMY_' + tracer, raw_scans, good_scans))

    flows, summaries, missingness, phases, exclusions, selected_sets = [], [], [], [], [], {}
    for route, all_pet, eligibility in routes:
        pet = eligibility if isinstance(eligibility, pd.DataFrame) else all_pet[eligibility].copy()
        if route.startswith('FDG'):
            pet = pet.copy()
            pet['TRACER'] = 'FDG'
        potential = blood.merge(pet, on='RID', how='inner', validate='many_to_many')
        potential['signed_pet_minus_blood_days'] = (potential.pet_date - potential.blood_date).dt.days
        potential['blood_pet_gap_days'] = potential.signed_pet_minus_blood_days.abs()
        potential = potential.sort_values(['RID', 'blood_pet_gap_days', 'blood_date', 'pet_date', 'blood_source_row'])
        selected = potential.drop_duplicates('RID').copy()
        assert selected.RID.is_unique
        if 'PTID_pet' in selected:
            assert selected.PTID.eq(selected.PTID_pet).all(), 'RID/PTID mismatch'
        records = []
        for row in selected.to_dict('records'):
            diagnoses = diagnosis_groups.get(row['RID'])
            near_blood = nearest_diagnosis(diagnoses, row['blood_date'])
            near_pet = nearest_diagnosis(diagnoses, row['pet_date'])
            row.update(dx_label=near_blood['label'], dx_date=near_blood['date'], dx_gap_days=near_blood['gap'],
                       dx_source_rows=near_blood['source_rows'], dx_date_source=near_blood['date_source'],
                       dx_match_status=near_blood['status'], pet_dx_label=near_pet['label'],
                       pet_dx_date=near_pet['date'], pet_dx_gap_days=near_pet['gap'], pet_dx_status=near_pet['status'])
            span_dates = [row['blood_date'], row['pet_date']]
            if pd.notna(near_blood['date']):
                span_dates.append(near_blood['date'])
            row['observed_diagnosis_conflict'] = has_conflict(diagnoses, min(span_dates), max(span_dates), near_blood['label'])
            if pd.notna(near_pet['date']):
                span_dates.append(near_pet['date'])
            row['expanded_diagnosis_conflict'] = has_conflict(diagnoses, min(span_dates), max(span_dates), near_blood['label'])
            row['both_diagnoses_concordant_90d'] = (near_pet['status'] == 'matched'
                and near_pet['gap'] <= 90 and near_pet['label'] == near_blood['label']
                and not row['expanded_diagnosis_conflict'])
            records.append(row)
        selected = pd.DataFrame(records, columns=list(selected.columns) + [
            'dx_label', 'dx_date', 'dx_gap_days', 'dx_source_rows', 'dx_date_source', 'dx_match_status', 'pet_dx_label', 'pet_dx_date',
            'pet_dx_gap_days', 'pet_dx_status', 'observed_diagnosis_conflict',
            'expanded_diagnosis_conflict', 'both_diagnoses_concordant_90d'])
        selected['label'] = selected.dx_label.map({1: 'CN', 2: 'MCI', 3: 'Dementia'})
        save_csv(potential, out / 'restricted' / f'{route}_all_candidate_pairs.csv')
        save_csv(selected, out / 'restricted' / f'{route}_selected_before_labels.csv')
        selected_sets[route] = selected
        raw_pet_ids = set(all_pet.RID)
        good_pet_ids = set(pet.RID)
        for window in [365, 180]:
            stage_sets = [('blood_source_subjects', set(blood_raw.RID)),
                          ('blood_eligible_subjects', set(blood.RID)),
                          ('any_pet_record', set(blood.RID) & raw_pet_ids),
                          ('qc_eligible_pet', set(blood.RID) & good_pet_ids)]
            stages = [
                ('within_blood_pet_window', selected.blood_pet_gap_days.le(window)),
                ('nearest_diagnosis_unambiguous', selected.dx_match_status.eq('matched')),
                ('diagnosis_within_90d', selected.dx_gap_days.le(90)),
                ('CN_or_MCI', selected.dx_label.isin([1, 2])),
                ('no_observed_label_conflict', ~selected.observed_diagnosis_conflict.astype(bool)),
            ]
            included = pd.Series(True, index=selected.index)
            for stage, mask in stages:
                included &= mask
                stage_sets.append((stage, set(selected.loc[included, 'RID'])))
            previous = len(stage_sets[0][1])
            disposition = {}
            for index, (stage, ids) in enumerate(stage_sets):
                flows.append({'route': route, 'window_days': window, 'stage': stage,
                              'subjects': len(ids), 'excluded_at_stage': 0 if index == 0 else previous-len(ids)})
                if index:
                    for rid in stage_sets[index-1][1] - ids:
                        disposition[rid] = stage
                previous = len(ids)
            for rid in stage_sets[-1][1]:
                disposition[rid] = 'included'
            exclusions.extend({'route': route, 'window_days': window, 'RID': rid, 'disposition': reason}
                              for rid, reason in disposition.items())
            cohort = selected.loc[included].copy()
            assert cohort.RID.is_unique
            assert cohort.blood_pet_gap_days.le(window).all() and cohort.dx_gap_days.le(90).all()
            save_csv(cohort, out / 'restricted' / f'cohort_{route}_{window}d.csv')
            core = cohort[['pT217_F', 'AB42_AB40_F']].notna().all(axis=1)
            quanterix_panel = cohort[['pT217_F', 'AB42_AB40_F', 'NfL_Q', 'GFAP_Q']].notna().all(axis=1)
            fujirebio_panel = cohort[['pT217_F', 'AB42_AB40_F', 'NfL_F', 'GFAP_F']].notna().all(axis=1)
            item = {'route': route, 'window_days': window, 'subjects': len(cohort),
                    'CN': int(cohort.label.eq('CN').sum()), 'MCI': int(cohort.label.eq('MCI').sum()),
                    'gap_median_days': cohort.blood_pet_gap_days.median(),
                    'gap_q25_days': cohort.blood_pet_gap_days.quantile(.25),
                    'gap_q75_days': cohort.blood_pet_gap_days.quantile(.75),
                    'gap_max_days': cohort.blood_pet_gap_days.max(),
                    'dx_gap_median_days': cohort.dx_gap_days.median(),
                    'core_complete': int(core.sum()), 'quanterix_panel_complete': int(quanterix_panel.sum()),
                    'fujirebio_panel_complete': int(fujirebio_panel.sum()),
                    'batch3_rows': int(cohort.batch3_comment.sum()),
                    'demographics_complete': int(cohort[['sex_code', 'age_at_blood_years_approx', 'education_years']].notna().all(axis=1).sum()),
                    'quanterix_panel_and_demographics': int((quanterix_panel & cohort[['sex_code', 'age_at_blood_years_approx', 'education_years']].notna().all(axis=1)).sum()),
                    'birth_month_conflicts': int(cohort.birth_month_conflict.sum()),
                    'registry_sourced_diagnosis': int(cohort.dx_date_source.eq('REGISTRY_same_phase_visit').sum()),
                    'blood_registry_gap_over_90d': int(cohort.blood_minus_registry_days.abs().gt(90).sum()),
                    'both_diagnoses_concordant_90d': int(cohort.both_diagnoses_concordant_90d.sum()),
                    'blood_diagnosis_within_30d': int(cohort.dx_gap_days.le(30).sum())}
            for panel_name, panel_mask in [('core', core), ('quanterix_panel', quanterix_panel),
                                          ('fujirebio_panel', fujirebio_panel),
                                          ('both_diagnoses_90d', cohort.both_diagnoses_concordant_90d.astype(bool))]:
                for label in ['CN', 'MCI']:
                    item[f'{panel_name}_{label}'] = int((panel_mask & cohort.label.eq(label)).sum())
            summaries.append(item)
            for feature in FEATURES + ['sex_code', 'age_at_blood_years_approx', 'education_years']:
                missingness.append({'route': route, 'window_days': window, 'feature': feature,
                                    'observed': int(cohort[feature].notna().sum()), 'total': len(cohort),
                                    'missing_fraction': cohort[feature].isna().mean()})
            for phase, group in cohort.groupby('blood_phase'):
                phases.append({'route': route, 'window_days': window, 'blood_phase': phase,
                               'subjects': len(group), 'CN': int(group.label.eq('CN').sum()),
                               'MCI': int(group.label.eq('MCI').sum())})
        cohort180 = pd.read_csv(out / 'restricted' / f'cohort_{route}_180d.csv')
        cohort365 = pd.read_csv(out / 'restricted' / f'cohort_{route}_365d.csv')
        assert set(cohort180.RID) <= set(cohort365.RID)

    flow = pd.DataFrame(flows)
    summary = pd.DataFrame(summaries)
    save_csv(flow, out / 'cohort_flow.csv')
    save_csv(summary, out / 'cohort_summary.csv')
    save_csv(pd.DataFrame(missingness), out / 'cohort_feature_coverage.csv')
    save_csv(pd.DataFrame(phases), out / 'cohort_phase_counts.csv')
    save_csv(pd.DataFrame(exclusions), out / 'restricted' / 'participant_dispositions.csv')
    checks = {
        'all_cohorts_one_row_per_subject': True,
        'all_180d_cohorts_nested_in_365d': True,
        'all_selected_labels_within_90d': True,
        'all_amyloid_IDs_consistent': True,
        'input_files': len(inventory), 'blood_rows': len(blood_raw), 'blood_subjects': blood_raw.RID.nunique(),
        'diagnosis_rows_originally_missing_date': int(diagnosis_raw.dx_observed_date.isna().sum()),
        'diagnosis_rows_missing_date_after_registry': int(diagnosis_raw.dx_date.isna().sum()),
        'diagnosis_valid_labels_filled_from_registry': int((diagnosis_raw.dx_observed_date.isna() & diagnosis_raw.registry_date.notna() & diagnosis_raw.DIAGNOSIS.isin([1,2,3])).sum()),
        'diagnosis_observed_registry_difference_over_90d': int(diagnosis_raw.dx_minus_registry_days.abs().gt(90).sum()),
        'diagnosis_conflicting_dates': int(diagnosis_dates.dx_ambiguous.sum()),
        'fdg_scan_count': len(fdg), 'fdg_subjects': fdg.RID.nunique(),
        'amyloid_scan_rows': len(amy_raw), 'amyloid_subjects': amy_raw.RID.nunique(),
        'amyloid_duplicate_same_tracer_dates': int(amy_raw.duplicated(['RID', 'pet_date', 'TRACER'], keep=False).sum()),
        'blood_ratio_max_absolute_rounding_difference': float(ratio_diff.max()),
        'missing_files': [],
        'diagnosis_date_policy': date_policy,
        'runtime': {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__},
    }
    (out / 'audit_checks.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2, default=int))
    print(summary.to_string(index=False))
    print('\nFDG QC', fdg.qc_status.value_counts().to_dict())
    print('\nCHECKS', json.dumps(checks, ensure_ascii=False, default=int))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--diagnosis-date-policy', choices=['observed', 'registry'], default='observed')
    args = parser.parse_args()
    main(args.input, args.output, args.diagnosis_date_policy)
