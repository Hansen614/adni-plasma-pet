"""M2 demographic + FBP summary SUVR baseline, fixed patient/nested CV splits."""
from pathlib import Path
import json
import platform
import shutil
import warnings
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_m1 import metrics, sha, save, write_json, DEMO, FEATURES as M1_FEATURES

SEED=20261106
FEATURES=DEMO+['SUMMARY_SUVR']
CONT=['age_at_blood_years_approx','education_years','SUMMARY_SUVR']
PROJECT=Path('outputs/FBP_ADNI4_Project_v01')
M0=Path('outputs/M0_Demographics_v01')
M1=Path('outputs/M1_Blood_v01')
OUT=Path('outputs/M2_PET_v01')
KEYS=['RID','target_mci','outer_fold']


def fit_m2(d,out,reference_inner):
    (out/'restricted').mkdir(parents=True,exist_ok=True)
    X=d[FEATURES];y=d.target_mci.to_numpy()
    p=np.full(len(d),np.nan);coverage=np.zeros(len(d),int)
    folds=[];tuning=[];coefficients=[];splits=[];scalers=[]
    for fold in range(1,6):
        tr=np.flatnonzero(d.outer_fold.ne(fold));te=np.flatnonzero(d.outer_fold.eq(fold))
        assert set(d.iloc[tr].RID).isdisjoint(d.iloc[te].RID)
        inner=list(StratifiedKFold(3,shuffle=True,random_state=SEED+fold).split(X.iloc[tr],y[tr]))
        for j,(it,iv) in enumerate(inner,1):
            assert set(tr[it]).isdisjoint(te) and set(tr[iv]).isdisjoint(te)
            for role,idx in [('train',tr[it]),('validation',tr[iv])]:
                splits.extend({'outer_fold':fold,'inner_fold':j,'role':role,'RID':int(d.iloc[i].RID)} for i in idx)
        pipe=Pipeline([('preprocess',ColumnTransformer([
            ('continuous',StandardScaler(),CONT),('sex','passthrough',['sex_female'])],remainder='drop')),
            ('classifier',LogisticRegression(solver='lbfgs',max_iter=2000,tol=1e-8,class_weight=None,random_state=SEED))])
        search=GridSearchCV(pipe,{'classifier__C':[.1,1.,10.]},scoring='roc_auc',cv=inner,
                            n_jobs=1,refit=True,error_score='raise')
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            search.fit(X.iloc[tr],y[tr])
        model=search.best_estimator_
        p[te]=model.predict_proba(X.iloc[te])[:,1];coverage[te]+=1
        scaler=model['preprocess'].named_transformers_['continuous']
        np.testing.assert_allclose(scaler.mean_,X.iloc[tr][CONT].mean())
        np.testing.assert_allclose(scaler.var_,X.iloc[tr][CONT].var(ddof=0))
        for k,f in enumerate(CONT):
            scalers.append({'fold':fold,'feature':f,'train_mean':scaler.mean_[k],'train_sd':scaler.scale_[k],'train_n':len(tr)})
        clf=model['classifier'];assert clf.n_features_in_==4 and clf.n_iter_.max()<2000
        z=model['preprocess'].transform(X.iloc[te])
        manual=1/(1+np.exp(-(z@clf.coef_[0]+clf.intercept_[0])))
        np.testing.assert_allclose(manual,p[te],atol=1e-12)
        dest=out/'restricted'/f'M2_fold_{fold}.joblib';joblib.dump(model,dest)
        np.testing.assert_allclose(joblib.load(dest).predict_proba(X.iloc[te])[:,1],p[te])
        folds.append({'fold':fold,'train_n':len(tr),'test_n':len(te),'test_CN':int(sum(y[te]==0)),
            'test_MCI':int(sum(y[te]==1)),'selected_C':search.best_params_['classifier__C'],
            'inner_mean_auc':search.best_score_,**metrics(y[te],p[te])})
        for row in pd.DataFrame(search.cv_results_).to_dict('records'):
            tuning.append({'fold':fold,'C':row['param_classifier__C'],'inner_mean_auc':row['mean_test_score'],
                           'inner_sd_auc':row['std_test_score'],'rank':int(row['rank_test_score'])})
        for f,coef in zip(CONT+['sex_female'],clf.coef_[0]):
            coefficients.append({'fold':fold,'feature':f,'coefficient':float(coef),'odds_ratio':float(np.exp(coef)),
                'unit':'female versus male' if f=='sex_female' else 'one training SD of raw value',
                'interpretation':'regularized conditional association, not causal'})
    assert np.isfinite(p).all() and (coverage==1).all() and ((p>0)&(p<1)).all()
    pos=p[y==1];neg=p[y==0]
    np.testing.assert_allclose(roc_auc_score(y,p),((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))
    split=pd.DataFrame(splits);keys=['outer_fold','inner_fold','role','RID']
    previous=pd.read_csv(reference_inner)
    assert split.sort_values(keys).reset_index(drop=True).equals(previous.sort_values(keys).reset_index(drop=True))
    save(split,out/'restricted/inner_split_manifest.csv')
    save(d[KEYS+FEATURES],out/'restricted/input_snapshot.csv')
    save(pd.DataFrame(folds),out/'M2_fold_metrics.csv');save(pd.DataFrame(tuning),out/'inner_cv_tuning.csv')
    save(pd.DataFrame(coefficients),out/'coefficients_by_fold.csv');save(pd.DataFrame(scalers),out/'scaler_audit.csv')
    return p


def load_prior(d,path,model_paths):
    old=pd.read_csv(path).sort_values('RID').reset_index(drop=True)
    assert old[KEYS].equals(d[KEYS])
    for name,features in [('M0',DEMO),('M1',M1_FEATURES)]:
        for fold in range(1,6):
            idx=d.outer_fold.eq(fold)
            model=joblib.load(model_paths[name]/'restricted'/f'{name}_fold_{fold}.joblib')
            np.testing.assert_allclose(model.predict_proba(d.loc[idx,features])[:,1],old.loc[idx,'p_MCI_'+name],atol=1e-12)
    return {name:old['p_MCI_'+name].to_numpy() for name in ['M0','M1']}


def evaluate(d,p,out,full=True):
    y=d.target_mci.to_numpy();names=['M0','M1','M2']
    overall={n:metrics(y,p[n]) for n in names}
    metrics_names=list(overall['M0']) if full else ['roc_auc','balanced_accuracy','brier_score']
    def get_metrics(y,p):
        if full:return metrics(y,p)
        return {'roc_auc':roc_auc_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p>=.5),
                'brier_score':brier_score_loss(y,p)}
    rng=np.random.default_rng(SEED+1000)
    groups=[np.flatnonzero(y==k) for k in [0,1]]
    boot=np.empty((2000,3,len(metrics_names)))
    for b in range(2000):
        ids=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        for j,n in enumerate(names):
            m=get_metrics(y[ids],p[n][ids]);boot[b,j,:]=[m[k] for k in metrics_names]
        if b in [499,999,1499]:print(f'{out.name}: paired bootstrap {b+1}/2000',flush=True)
    estimates=[];contrasts=[]
    for k,metric in enumerate(metrics_names):
        for j,name in enumerate(names):
            lo,hi=np.quantile(boot[:,j,k],[.025,.975])
            estimates.append({'model':name,'metric':metric,'estimate':overall[name][metric],
                              'conditional_ci_low':lo,'conditional_ci_high':hi})
        for a,b in [('M2','M0'),('M2','M1'),('M1','M0')]:
            lo,hi=np.quantile(boot[:,names.index(a),k]-boot[:,names.index(b),k],[.025,.975])
            contrasts.append({'comparison':a+'_minus_'+b,'metric':metric,'delta':overall[a][metric]-overall[b][metric],
                              'conditional_ci_low':lo,'conditional_ci_high':hi})
    save(pd.DataFrame(estimates),out/'model_metrics.csv');save(pd.DataFrame(contrasts),out/'paired_differences.csv')
    paired=d[KEYS].copy()
    for name in names:
        paired['p_MCI_'+name]=p[name];paired['prediction_'+name]=(p[name]>=.5).astype(int)
    save(paired,out/'restricted/paired_oof_predictions.csv')
    fold_metrics=[]
    for fold in range(1,6):
        mask=d.outer_fold.eq(fold).to_numpy()
        fold_metrics.append({'fold':fold,**{n+'_auc':roc_auc_score(y[mask],p[n][mask]) for n in names}})
    fold_metrics=pd.DataFrame(fold_metrics)
    for n in ['M0','M1']:fold_metrics['M2_minus_'+n]=fold_metrics.M2_auc-fold_metrics[n+'_auc']
    save(fold_metrics,out/'paired_fold_auc.csv')
    transitions=[]
    for comparator in ['M0','M1']:
        before=p[comparator]>=.5;after=p['M2']>=.5
        for label in [0,1]:
            g=y==label
            transitions.append({'comparator':comparator,'class':'MCI' if label else 'CN',
                'previous_wrong_M2_right':int((g & (before!=y)&(after==y)).sum()),
                'previous_right_M2_wrong':int((g & (before==y)&(after!=y)).sum())})
    save(pd.DataFrame(transitions),out/'prediction_transitions.csv')
    result={'n':len(d),'CN':int(sum(y==0)),'MCI':int(sum(y==1)),'metrics':overall,
            'confusion_matrices':{n:confusion_matrix(y,p[n]>=.5,labels=[0,1]).tolist() for n in names},
            'auc_differences':[r for r in contrasts if r['metric']=='roc_auc'],
            'fold_auc':fold_metrics.to_dict('records')}
    write_json(result,out/'comparison_results.json')
    return result


def main():
    (OUT/'restricted').mkdir(parents=True,exist_ok=True)
    datapath=PROJECT/'restricted/model_matrix_293.csv'
    d=pd.read_csv(datapath).sort_values('RID').reset_index(drop=True)
    prov=pd.read_csv(PROJECT/'restricted/cohort_293_with_provenance.csv').sort_values('RID').reset_index(drop=True)
    foldfile=PROJECT/'restricted/fixed_outer_folds.csv'
    assert d[KEYS].equals(pd.read_csv(foldfile).sort_values('RID').reset_index(drop=True))
    assert len(d)==293 and d.RID.is_unique and d.target_mci.value_counts().to_dict()=={0:190,1:103}
    assert d.RID.equals(prov.RID) and np.isfinite(d[FEATURES]).all().all() and d.SUMMARY_SUVR.gt(0).all()
    for f in FEATURES:np.testing.assert_allclose(d[f],prov[f])
    old_config=json.loads((M1/'run_config.json').read_text())
    assert sha(datapath)==old_config['source_sha256']['data'] and sha(foldfile)==old_config['source_sha256']['folds']
    source=next((Path('database')).glob('UCBERKELEY_AMY_*.csv'))
    raw=pd.read_csv(source,low_memory=False)
    selected=raw.iloc[(pd.to_numeric(prov.pet_source_rows)-2).astype(int)].reset_index(drop=True)
    assert selected.RID.equals(prov.RID)
    assert selected.LONIUID.astype(str).equals(prov.LONIUID.astype(str))
    assert selected.SCANDATE.equals(prov.pet_date) and selected.TRACER.eq('FBP').all() and selected.qc_flag.eq(2).all()
    np.testing.assert_allclose(selected.SUMMARY_SUVR,d.SUMMARY_SUVR)
    np.testing.assert_allclose(selected.WHOLECEREBELLUM_SUVR,1.)
    config={'model':'M2','status':'prespecified_before_fit','date':'2026-11-06','features':FEATURES,
        'meaning':'Demographics plus PET summary; no blood. M2-M0 quantifies PET incremental discrimination over demographics.',
        'estimator':'L2 regularized logistic regression','C_grid':[.1,1.,10.],'class_weight':None,'threshold':.5,
        'preprocessing':'Raw age, education and already whole-cerebellum-normalized SUMMARY_SUVR standardized within each training fold; binary sex passthrough. No log PET, renormalization, imputation or outlier deletion.',
        'validation':'Existing 5 outer folds; identical 3 inner folds to M0/M1; seed 20261106+outer fold; AUC tuning; first ascending C resolves ties',
        'bootstrap':'2000 paired class-stratified patient resamples, seed20262106, fixed OOF predictions, conditional uncertainty only',
        'sensitivities':['Reuse independently refitted M0/M1 in exclude_batch3 and both_diagnoses_90d; fit M2 on precisely same subjects and splits'],
        'hashes':{'input':sha(datapath),'folds':sha(foldfile),'raw_pet':sha(source),'provenance':sha(PROJECT/'restricted/cohort_293_with_provenance.csv'),
            'M0_predictions':sha(M0/'restricted/M0_oof_predictions.csv'),'M1_paired_predictions':sha(M1/'restricted/paired_oof_predictions.csv'),
            'script':sha(__file__),'helper':sha(Path(__file__).with_name('run_m1.py'))}}
    write_json(config,OUT/'run_config.json')
    print('Inputs verified against original PET RID, date, image ID, QC and SUVR. Fitting M2.',flush=True)
    predictions=load_prior(d,M1/'restricted/paired_oof_predictions.csv',{'M0':M0,'M1':M1})
    predictions['M2']=fit_m2(d,OUT,M0/'restricted/inner_split_manifest.csv')
    print('Five folds completed; estimating paired uncertainty.',flush=True)
    result=evaluate(d,predictions,OUT)
    original=pd.read_csv(M1/'M0_vs_M1_metrics.csv').set_index('metric')
    estimates=pd.read_csv(OUT/'model_metrics.csv')
    for row in estimates[estimates.model.isin(['M0','M1'])].itertuples():
        np.testing.assert_allclose([row.estimate,row.conditional_ci_low,row.conditional_ci_high],
            original.loc[row.metric,[row.model,row.model+'_ci_low',row.model+'_ci_high']].to_numpy(float))
    print(json.dumps({'primary_metrics':result['metrics'],'auc_differences':result['auc_differences']},ensure_ascii=False),flush=True)
    sensitivities=[]
    for name,mask in [('exclude_batch3',~prov.batch3_comment),('both_diagnoses_90d',prov.both_diagnoses_concordant_90d)]:
        sub=d[mask].reset_index(drop=True);previous=M1/'sensitivity'/name;dest=OUT/'sensitivity'/name
        print(f'Sensitivity {name}: {len(sub)} matched patients.',flush=True)
        p=load_prior(sub,previous/'restricted/paired_oof_predictions.csv',{'M0':previous/'M0','M1':previous/'M1'})
        p['M2']=fit_m2(sub,dest,previous/'M0/restricted/inner_split_manifest.csv')
        sensitivity=evaluate(sub,p,dest,full=False)
        sensitivities.append({'analysis':name,'n':len(sub),**{n+'_auc':sensitivity['metrics'][n]['roc_auc'] for n in ['M0','M1','M2']},
            **{r['comparison']+k:r[v] for r in sensitivity['auc_differences'] if r['comparison'].startswith('M2')
               for k,v in [('_delta','delta'),('_low','conditional_ci_low'),('_high','conditional_ci_high')]}})
    save(pd.DataFrame(sensitivities),OUT/'sensitivity_summary.csv')
    desc=[]
    for label,g in d.groupby('target_mci'):
        x=g.SUMMARY_SUVR
        desc.append({'group':'MCI' if label else 'CN','n':len(g),'median':x.median(),'q25':x.quantile(.25),
                     'q75':x.quantile(.75),'mean':x.mean(),'sd':x.std(),'min':x.min(),'max':x.max()})
    save(pd.DataFrame(desc),OUT/'pet_descriptives.csv')
    checks={'same_293_patients_labels_outer_folds':True,'same_inner_cv_as_M0_M1':True,
        'original_PET_RID_scan_date_LONIUID_QC_SUVR_verified':True,'whole_cerebellum_reference_verified':True,
        'four_whitelisted_inputs_only':True,'no_imputation_outlier_deletion_or_threshold_tuning':True,
        'all_scalers_fit_within_training':True,'no_subject_overlap_train_test':True,'one_oof_prediction_each':True,
        'all_fits_converged':True,'manual_probability_and_auc_verified':True,'saved_models_reproduce_predictions':True,
        'prior_M0_M1_saved_models_predictions_metrics_and_CIs_reproduced':True,'sensitivities_use_identical_previously_refit_comparators':True}
    write_json(checks,OUT/'validation_checks.json')
    write_json({'status':'completed_internal_cross_validation','primary':result,'sensitivity':sensitivities,
        'limitations':['No external/site-independent validation','Conditional fixed-OOF bootstrap; no full retraining uncertainty',
                      'M2 is demographics plus single PET summary, not PET-only without demographics or image CNN',
                      'Cannot infer incremental PET value beyond blood until M3 is evaluated']},OUT/'M2_results.json')
    write_json({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,
                'scikit-learn':sklearn.__version__,'joblib':joblib.__version__},OUT/'runtime_versions.json')
    shutil.copy2(__file__,OUT/'run_m2.py');shutil.copy2(Path(__file__).with_name('run_m1.py'),OUT/'run_m1.py')
    print('M2, matched comparisons and two sensitivity analyses completed and verified.',flush=True)

if __name__=='__main__':main()
