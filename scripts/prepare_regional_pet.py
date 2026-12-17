"""Prepare an explicitly exploratory regional PET analysis, before fitting it."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

ROOT=Path('.')
PROJECT=Path('outputs/FBP_ADNI4_Project_v01')
OUT=Path('outputs/Regional_PET_LR_v01')
(OUT/'restricted').mkdir(parents=True,exist_ok=True)
GROUPS={
 'FRONTAL':['CAUDALMIDDLEFRONTAL','LATERALORBITOFRONTAL','MEDIALORBITOFRONTAL','PARSOPERCULARIS','PARSORBITALIS','PARSTRIANGULARIS','ROSTRALMIDDLEFRONTAL','SUPERIORFRONTAL','FRONTALPOLE'],
 'CINGULATE':['CAUDALANTERIORCINGULATE','ISTHMUSCINGULATE','POSTERIORCINGULATE','ROSTRALANTERIORCINGULATE'],
 'PARIETAL':['INFERIORPARIETAL','PRECUNEUS','SUPERIORPARIETAL','SUPRAMARGINAL'],
 'TEMPORAL':['INFERIORTEMPORAL','MIDDLETEMPORAL','SUPERIORTEMPORAL']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(d,name,private=False):d.to_csv(OUT/('restricted' if private else '')/name,index=False,encoding='utf-8-sig')
rawpath=next((ROOT/'database').glob('UCBERKELEY_AMY_*.csv'))
methodpath=ROOT/'database/ADNI_UCBerkeley_AmyloidPET_Methods_v3_2025-06-30.pdf'
raw=pd.read_csv(rawpath,low_memory=False)
datafile=PROJECT/'restricted/model_matrix_293.csv'
provfile=PROJECT/'restricted/cohort_293_with_provenance.csv'
foldfile=PROJECT/'restricted/fixed_outer_folds.csv'
d=pd.read_csv(datafile).sort_values('RID').reset_index(drop=True)
p=pd.read_csv(provfile).sort_values('RID').reset_index(drop=True)
keys=['RID','target_mci','outer_fold']
assert d[keys].equals(pd.read_csv(foldfile).sort_values('RID').reset_index(drop=True))
assert len(d)==293 and d.RID.is_unique and d.RID.equals(p.RID)
old=json.loads(Path('outputs/M3_Fusion_v01/run_config.json').read_text())
assert sha(datafile)==old['hashes']['input'] and sha(rawpath)==old['hashes']['pet_source']
a=raw.iloc[(pd.to_numeric(p.pet_source_rows)-2).astype(int)].reset_index(drop=True)
assert a.RID.equals(d.RID) and a.LONIUID.astype(str).equals(p.LONIUID.astype(str))
assert a.SCANDATE.equals(p.pet_date) and a.TRACER.eq('FBP').all() and a.qc_flag.eq(2).all()
np.testing.assert_allclose(a.SUMMARY_SUVR,d.SUMMARY_SUVR)
np.testing.assert_allclose(a.WHOLECEREBELLUM_SUVR,1)
rows=[];audit=p[['RID','PTID','LONIUID','pet_date','pet_source_file','pet_source_rows']].copy()
totalnum=np.zeros(len(d));totalvolume=np.zeros(len(d));lr_max_error=0
regional=[]
for group,rois in GROUPS.items():
    cols=['CTX_'+r+'_SUVR' for r in rois];vols=['CTX_'+r+'_VOLUME' for r in rois]
    s=a[cols].to_numpy(float);v=a[vols].to_numpy(float)
    assert np.isfinite(s).all() and np.isfinite(v).all() and (s>0).all() and (v>0).all()
    numerator=(s*v).sum(axis=1);volume=v.sum(axis=1)
    feature='PET_'+group+'_SUVR';regional.append(feature)
    d[feature]=numerator/volume
    audit[feature]=d[feature];audit[group+'_AGGREGATION_VOLUME']=volume
    totalnum+=numerator;totalvolume+=volume
    for roi in rois:
        lh=a['CTX_LH_'+roi+'_VOLUME'];rh=a['CTX_RH_'+roi+'_VOLUME']
        np.testing.assert_allclose(lh+rh,a['CTX_'+roi+'_VOLUME'])
        bilateral=(a['CTX_LH_'+roi+'_SUVR']*lh+a['CTX_RH_'+roi+'_SUVR']*rh)/(lh+rh)
        error=float(abs(bilateral-a['CTX_'+roi+'_SUVR']).max());lr_max_error=max(lr_max_error,error)
        assert error<.0011
        rows.append({'group':group,'feature':feature,'bilateral_roi':roi,
                     'suvr_column':'CTX_'+roi+'_SUVR','weight_column':'CTX_'+roi+'_VOLUME',
                     'definition_source':'Berkeley Methods 2025 Appendix 1, PDF pages 10-11',
                     'aggregation':'sum(SUVR * ROI volume) / sum(ROI volume); no label-dependent selection'})
audit['reconstructed_summary']=totalnum/totalvolume
audit['provided_summary']=a.SUMMARY_SUVR
audit['summary_absolute_difference']=abs(audit.reconstructed_summary-a.SUMMARY_SUVR)
np.testing.assert_allclose(totalvolume,a.SUMMARY_VOLUME)
assert audit.summary_absolute_difference.max()<.0011
save(pd.DataFrame(rows),'roi_definitions.csv')
save(d,'regional_model_matrix_293.csv',True)
save(audit,'aggregation_audit.csv',True)
save(a[['RID','LONIUID','SCANDATE','TRACER','qc_flag','WHOLECEREBELLUM_SUVR','SUMMARY_SUVR','SUMMARY_VOLUME']+
       [x for r in rows for x in [r['suvr_column'],r['weight_column']]]], 'raw_roi_snapshot.csv',True)
save(d[regional].corr().reset_index(names='feature'),'regional_correlations.csv')
summary={'status':'features_prepared_no_regional_models_fitted','n':293,'CN':190,'MCI':103,
    'new_downloads_required':False,'bilateral_subregions':20,'predictor_groups':4,
    'missing_or_nonpositive_ROI_rows':0,'missing_or_nonpositive_volume_rows':0,
    'same_patients_labels_and_folds':True,'same_scan_ID_dates_FBP_full_pipeline_QC':True,
    'subregion_volume_sum_equals_summary_volume':True,
    'max_summary_reconstruction_difference':float(audit.summary_absolute_difference.max()),
    'max_left_right_vs_bilateral_difference':lr_max_error,
    'pairwise_regional_correlation_range':[float(d[regional].corr().to_numpy()[np.triu_indices(4,1)].min()),float(d[regional].corr().to_numpy()[np.triu_indices(4,1)].max())]}
(OUT/'feature_readiness.json').write_text(json.dumps(summary,indent=2))
demo=['age_at_blood_years_approx','sex_female','education_years'];blood=['pT217_F','AB42_AB40_F','NfL_F','GFAP_F']
plan={'version':'0.1','date':'2026-11-06','status':'fixed_before_regional_fitting_but_designed_after_M3_results',
 'classification':'Exploratory follow-up on the already examined cohort; not a new independent confirmatory validation',
 'question':'Does replacing one overall FBP SUVR with four method-defined cortical regional aggregates improve discrimination or incremental value over blood?',
 'feature_definition':GROUPS,'feature_source':methodpath.name+' Appendix 1',
 'aggregation':'Volume-weighted bilateral subregion means; volume used as a weight only, not an additional predictor. All SUVRs already normalized by whole cerebellum. No extra reference normalization.',
 'models':{'M2R':demo+regional,'M3R':demo+blood+regional},
 'overall_SUVR_handling':'Replace the overall SUMMARY_SUVR, do not append it to the four highly correlated aggregates.',
 'primary_contrast':'M3R minus M3: regional fusion versus overall-SUVR fusion',
 'key_secondary_contrast':'M3R minus M1: regional PET incremental value over blood',
 'supporting_contrast':'M2R minus M2: regional versus overall PET, both with demographics',
 'reference_predictions':'Reuse verified M1/M2/M3 held-out predictions for these exact 293 subjects.',
 'training':'Same L2 logistic regression; C grid [0.1,1,10], same fixed outer5 and inner3 splits; inner AUC selection. Blood log2 and continuous variable standardization fitted within training folds only; sex passthrough. No imputation, outlier deletion, class weights or threshold tuning.',
 'metrics':['ROC AUC and paired differences','balanced_accuracy','sensitivity_MCI','specificity_CN','average_precision','Brier_score'],
 'threshold':0.5,'bootstrap':'2000 paired class-stratified resamples of fixed OOF predictions, seed20262106; conditional uncertainty, not full refitting/site uncertainty',
 'additional_checks':'Report fold consistency, coefficient stability and regional collinearity. Follow any apparent improvement with the same pre-existing Batch3 and diagnosis-concordance subset refits; no new cohort exclusion chosen to improve results.',
 'stop_rule':'One four-region feature definition and two models. No outcome-driven ROI additions/removals, no new threshold search, and no broader algorithm search in this supplement. Preserve negative findings and continue image preparation regardless of result.',
 'scope_limit':'These four composites coarsely describe regional uptake, not voxel-level image analysis; any gain may involve different weighting of burden as well as spatial distribution. No mechanistic claim.',
 'hashes':{'raw_pet':sha(rawpath),'method_pdf':sha(methodpath),'model_matrix':sha(datafile),'provenance':sha(provfile),'folds':sha(foldfile),
           'M3_predictions':sha('outputs/M3_Fusion_v01/restricted/paired_oof_predictions.csv')}}
(OUT/'regional_analysis_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
(OUT/'Preparation_Note.txt').write_text('2026-11-06 | 脑区PET逻辑回归补充实验：准备完成，尚未拟合。\n现有数据足够，无需补下载。\n沿用293人、原五折划分和内层调参规则。\n按Berkeley方法附录1的20个双侧子区，生成额叶、扣带、顶叶、外侧颞叶四个体积加权SUVR。\nM2R：人口学＋四脑区；M3R：人口学＋四项血液＋四脑区。\n主比较M3R−M3，关键次比较M3R−M1，辅助比较M2R−M2。\n总体SUVR被四脑区替代，不重复追加。体积只作权重。\n这是看到M3结果后设计的探索性补充，不能视为全新独立验证。\n详细规则见regional_analysis_plan.json，字段定义见roi_definitions.csv，患者级建模表保存在restricted。\n',encoding='utf-8')
shutil.copy2(__file__,OUT/'prepare_regional_pet.py')
print(json.dumps(summary,ensure_ascii=False,indent=2))
