"""M3 blood + PET fusion: fixed cohort, nested CV, paired saved M1 comparison."""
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
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from run_m1 import metrics, sha, save, write_json, DEMO, BLOOD

SEED=20261106
FEATURES=DEMO+BLOOD+['SUMMARY_SUVR']
CONT=['age_at_blood_years_approx','education_years']
PROJECT=Path('outputs/FBP_ADNI4_Project_v01')
M0=Path('outputs/M0_Demographics_v01');M1=Path('outputs/M1_Blood_v01');M2=Path('outputs/M2_PET_v01')
OUT=Path('outputs/M3_Fusion_v01')
KEYS=['RID','target_mci','outer_fold']
NAMES=['M0','M1','M2','M3']


def fit_m3(d,out,reference_inner):
    (out/'restricted').mkdir(parents=True,exist_ok=True)
    X=d[FEATURES];y=d.target_mci.to_numpy()
    p=np.full(len(d),np.nan);coverage=np.zeros(len(d),int)
    folds=[];tuning=[];coefficients=[];splits=[];scalers=[]
    transformed_names=CONT+['sex_female']+BLOOD+['SUMMARY_SUVR']
    for fold in range(1,6):
        tr=np.flatnonzero(d.outer_fold.ne(fold));te=np.flatnonzero(d.outer_fold.eq(fold))
        assert set(d.iloc[tr].RID).isdisjoint(d.iloc[te].RID)
        inner=list(StratifiedKFold(3,shuffle=True,random_state=SEED+fold).split(X.iloc[tr],y[tr]))
        for j,(it,iv) in enumerate(inner,1):
            assert set(tr[it]).isdisjoint(te) and set(tr[iv]).isdisjoint(te)
            for role,idx in [('train',tr[it]),('validation',tr[iv])]:
                splits.extend({'outer_fold':fold,'inner_fold':j,'role':role,'RID':int(d.iloc[i].RID)} for i in idx)
        pre=ColumnTransformer([
            ('demographics',StandardScaler(),CONT),('sex','passthrough',['sex_female']),
            ('blood',Pipeline([('log2',FunctionTransformer(np.log2,feature_names_out='one-to-one')),
                               ('scale',StandardScaler())]),BLOOD),
            ('pet',StandardScaler(),['SUMMARY_SUVR'])],remainder='drop')
        pipe=Pipeline([('preprocess',pre),('classifier',LogisticRegression(
            solver='lbfgs',max_iter=2000,tol=1e-8,class_weight=None,random_state=SEED))])
        search=GridSearchCV(pipe,{'classifier__C':[.1,1.,10.]},scoring='roc_auc',cv=inner,
                            n_jobs=1,refit=True,error_score='raise')
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            search.fit(X.iloc[tr],y[tr])
        model=search.best_estimator_
        p[te]=model.predict_proba(X.iloc[te])[:,1];coverage[te]+=1
        for block,cols in [('demographics',CONT),('blood',BLOOD),('pet',['SUMMARY_SUVR'])]:
            scaler=model['preprocess'].named_transformers_[block]
            values=X.iloc[tr][cols]
            if block=='blood':scaler=scaler['scale'];values=np.log2(values)
            np.testing.assert_allclose(scaler.mean_,values.mean())
            np.testing.assert_allclose(scaler.var_,values.var(ddof=0))
            for k,f in enumerate(cols):
                scalers.append({'fold':fold,'feature':f,'scale_type':'log2' if block=='blood' else 'raw',
                    'train_mean':scaler.mean_[k],'train_sd':scaler.scale_[k],'train_n':len(tr)})
        clf=model['classifier'];assert clf.n_features_in_==8 and clf.n_iter_.max()<2000
        z=model['preprocess'].transform(X.iloc[te])
        manual=1/(1+np.exp(-(z@clf.coef_[0]+clf.intercept_[0])))
        np.testing.assert_allclose(manual,p[te],atol=1e-12)
        dest=out/'restricted'/f'M3_fold_{fold}.joblib';joblib.dump(model,dest)
        np.testing.assert_allclose(joblib.load(dest).predict_proba(X.iloc[te])[:,1],p[te])
        folds.append({'fold':fold,'train_n':len(tr),'test_n':len(te),'test_CN':int(sum(y[te]==0)),
            'test_MCI':int(sum(y[te]==1)),'selected_C':search.best_params_['classifier__C'],
            'inner_mean_auc':search.best_score_,**metrics(y[te],p[te])})
        for row in pd.DataFrame(search.cv_results_).to_dict('records'):
            tuning.append({'fold':fold,'C':row['param_classifier__C'],'inner_mean_auc':row['mean_test_score'],
                           'inner_sd_auc':row['std_test_score'],'rank':int(row['rank_test_score'])})
        for f,coef in zip(transformed_names,clf.coef_[0]):
            coefficients.append({'fold':fold,'feature':f,'coefficient':float(coef),'odds_ratio':float(np.exp(coef)),
                'unit':'female versus male' if f=='sex_female' else 'one training SD of '+('log2 value' if f in BLOOD else 'raw value'),
                'interpretation':'regularized conditional association, not causal or a significance test'})
    assert np.isfinite(p).all() and (coverage==1).all() and ((p>0)&(p<1)).all()
    pos=p[y==1];neg=p[y==0]
    np.testing.assert_allclose(roc_auc_score(y,p),((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))
    split=pd.DataFrame(splits);keys=['outer_fold','inner_fold','role','RID']
    previous=pd.read_csv(reference_inner)
    assert split.sort_values(keys).reset_index(drop=True).equals(previous.sort_values(keys).reset_index(drop=True))
    save(split,out/'restricted/inner_split_manifest.csv')
    save(d[KEYS+FEATURES],out/'restricted/input_snapshot.csv')
    save(pd.DataFrame(folds),out/'M3_fold_metrics.csv');save(pd.DataFrame(tuning),out/'inner_cv_tuning.csv')
    save(pd.DataFrame(coefficients),out/'coefficients_by_fold.csv');save(pd.DataFrame(scalers),out/'scaler_audit.csv')
    return p


def load_prior(d,path,model_paths):
    old=pd.read_csv(path).sort_values('RID').reset_index(drop=True)
    assert old[KEYS].equals(d[KEYS])
    for name,features in [('M0',DEMO),('M1',DEMO+BLOOD),('M2',DEMO+['SUMMARY_SUVR'])]:
        for fold in range(1,6):
            idx=d.outer_fold.eq(fold)
            model=joblib.load(model_paths[name]/'restricted'/f'{name}_fold_{fold}.joblib')
            np.testing.assert_allclose(model.predict_proba(d.loc[idx,features])[:,1],old.loc[idx,'p_MCI_'+name],atol=1e-12)
    return {name:old['p_MCI_'+name].to_numpy() for name in NAMES[:-1]}


def evaluate(d,p,out,full=True):
    y=d.target_mci.to_numpy()
    overall={n:metrics(y,p[n]) for n in NAMES}
    metric_names=list(overall['M0']) if full else ['roc_auc','balanced_accuracy','brier_score']
    def calculate(y,p):
        if full:return metrics(y,p)
        return {'roc_auc':roc_auc_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p>=.5),
                'brier_score':brier_score_loss(y,p)}
    rng=np.random.default_rng(SEED+1000)
    groups=[np.flatnonzero(y==k) for k in [0,1]]
    boot=np.empty((2000,4,len(metric_names)))
    for b in range(2000):
        ids=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        for j,n in enumerate(NAMES):
            m=calculate(y[ids],p[n][ids]);boot[b,j,:]=[m[k] for k in metric_names]
        if b in [499,999,1499]:print(f'{out.name}: paired bootstrap {b+1}/2000',flush=True)
    estimates=[];contrasts=[]
    for k,metric in enumerate(metric_names):
        for j,name in enumerate(NAMES):
            lo,hi=np.quantile(boot[:,j,k],[.025,.975])
            estimates.append({'model':name,'metric':metric,'estimate':overall[name][metric],
                              'conditional_ci_low':lo,'conditional_ci_high':hi})
        for comparator in ['M1','M2','M0']:
            lo,hi=np.quantile(boot[:,3,k]-boot[:,NAMES.index(comparator),k],[.025,.975])
            contrasts.append({'comparison':'M3_minus_'+comparator,'metric':metric,
                'delta':overall['M3'][metric]-overall[comparator][metric],
                'conditional_ci_low':lo,'conditional_ci_high':hi})
    save(pd.DataFrame(estimates),out/'model_metrics.csv');save(pd.DataFrame(contrasts),out/'paired_differences.csv')
    paired=d[KEYS].copy()
    for name in NAMES:
        paired['p_MCI_'+name]=p[name];paired['prediction_'+name]=(p[name]>=.5).astype(int)
    paired['probability_change_M3_minus_M1']=p['M3']-p['M1']
    save(paired,out/'restricted/paired_oof_predictions.csv')
    fold_metrics=[]
    for fold in range(1,6):
        mask=d.outer_fold.eq(fold).to_numpy()
        fold_metrics.append({'fold':fold,**{n+'_auc':roc_auc_score(y[mask],p[n][mask]) for n in NAMES}})
    fold_metrics=pd.DataFrame(fold_metrics)
    for n in ['M0','M1','M2']:fold_metrics['M3_minus_'+n]=fold_metrics.M3_auc-fold_metrics[n+'_auc']
    save(fold_metrics,out/'paired_fold_auc.csv')
    transitions=[]
    for comparator in ['M0','M1','M2']:
        before=p[comparator]>=.5;after=p['M3']>=.5
        for label in [0,1]:
            g=y==label
            transitions.append({'comparator':comparator,'class':'MCI' if label else 'CN',
                'previous_wrong_M3_right':int((g & (before!=y)&(after==y)).sum()),
                'previous_right_M3_wrong':int((g & (before==y)&(after!=y)).sum())})
    save(pd.DataFrame(transitions),out/'prediction_transitions.csv')
    result={'n':len(d),'CN':int(sum(y==0)),'MCI':int(sum(y==1)),'metrics':overall,
            'confusion_matrices':{n:confusion_matrix(y,p[n]>=.5,labels=[0,1]).tolist() for n in NAMES},
            'auc_differences':[r for r in contrasts if r['metric']=='roc_auc'],
            'fold_auc':fold_metrics.to_dict('records')}
    write_json(result,out/'comparison_results.json')
    return result


def check_previous_metrics(out,prior):
    current=pd.read_csv(out/'model_metrics.csv');old=pd.read_csv(prior/'model_metrics.csv')
    joined=current[current.model.ne('M3')].merge(old,on=['model','metric'],validate='one_to_one',suffixes=('_now','_old'))
    assert len(joined)==len(old)
    for field in ['estimate','conditional_ci_low','conditional_ci_high']:
        np.testing.assert_allclose(joined[field+'_now'],joined[field+'_old'],atol=1e-12)


def main():
    (OUT/'restricted').mkdir(parents=True,exist_ok=True)
    datapath=PROJECT/'restricted/model_matrix_293.csv';foldfile=PROJECT/'restricted/fixed_outer_folds.csv'
    d=pd.read_csv(datapath).sort_values('RID').reset_index(drop=True)
    provpath=PROJECT/'restricted/cohort_293_with_provenance.csv'
    prov=pd.read_csv(provpath).sort_values('RID').reset_index(drop=True)
    assert d[KEYS].equals(pd.read_csv(foldfile).sort_values('RID').reset_index(drop=True))
    assert len(d)==293 and d.RID.is_unique and d.target_mci.value_counts().to_dict()=={0:190,1:103}
    assert d.RID.equals(prov.RID) and np.isfinite(d[FEATURES]).all().all()
    assert d[BLOOD+['SUMMARY_SUVR']].gt(0).all().all()
    for f in FEATURES:np.testing.assert_allclose(d[f],prov[f])
    cfg1=json.loads((M1/'run_config.json').read_text());cfg2=json.loads((M2/'run_config.json').read_text())
    assert sha(datapath)==cfg1['source_sha256']['data']==cfg2['hashes']['input']
    assert sha(foldfile)==cfg1['source_sha256']['folds']==cfg2['hashes']['folds']
    assert sha(provpath)==cfg1['source_sha256']['provenance']==cfg2['hashes']['provenance']
    root=Path('database')
    bloodpath=next(root.glob('UPENN_PLASMA_FUJIREBIO*.csv'));petpath=next(root.glob('UCBERKELEY_AMY_*.csv'))
    assert sha(bloodpath)==cfg1['source_sha256']['blood_source'] and sha(petpath)==cfg2['hashes']['raw_pet']
    blood=pd.read_csv(bloodpath,low_memory=False).iloc[(prov.blood_source_row-2).astype(int)].reset_index(drop=True)
    pet=pd.read_csv(petpath,low_memory=False).iloc[(pd.to_numeric(prov.pet_source_rows)-2).astype(int)].reset_index(drop=True)
    assert blood.RID.equals(d.RID) and pet.RID.equals(d.RID) and blood.PHASE.eq('ADNI4').all()
    assert blood.EXAMDATE.equals(prov.blood_date) and pet.SCANDATE.equals(prov.pet_date)
    assert pet.LONIUID.astype(str).equals(prov.LONIUID.astype(str)) and pet.TRACER.eq('FBP').all() and pet.qc_flag.eq(2).all()
    np.testing.assert_allclose(blood[BLOOD],d[BLOOD]);np.testing.assert_allclose(pet.SUMMARY_SUVR,d.SUMMARY_SUVR)
    np.testing.assert_allclose(pet.WHOLECEREBELLUM_SUVR,1.)
    prior_hashes={str(p):sha(p) for folder in [M0,M1,M2] for p in folder.rglob('*') if p.is_file()}
    config={'model':'M3','date':'2026-11-06','status':'prespecified_before_fit','features':FEATURES,
      'meaning':'M1 plus one overall FBP PET summary SUVR; primary contrast M3 minus M1, secondary M3 minus M2',
      'estimator':'L2 logistic regression','C_grid':[.1,1.,10.],'class_weight':None,'threshold':.5,
      'preprocessing':'Exactly M1 demographic and log2-blood processing, plus training-fold StandardScaler for raw already normalized SUMMARY_SUVR. No imputation, outlier deletion, PET log transform or repeated normalization.',
      'validation':'Same saved outer folds and identical inner3-fold splits as M0/M1/M2; seed20261106+fold; inner AUC selection; first ascending C on ties',
      'bootstrap':'2000 paired patient resamples stratified by class, seed20262106, fixed OOF predictions; conditional uncertainty only, not full training/site uncertainty',
      'sensitivities':['exclude marked Batch3','both diagnoses <=90 days and concordant'],
      'hashes':{'input':sha(datapath),'folds':sha(foldfile),'provenance':sha(provpath),
         'blood_source':sha(bloodpath),'pet_source':sha(petpath),'M2_paired_predictions':sha(M2/'restricted/paired_oof_predictions.csv'),
         'script':sha(__file__),'helper':sha(Path(__file__).with_name('run_m1.py'))}}
    write_json(config,OUT/'run_config.json')
    print('Inputs and original measurements verified. Fitting M3 with eight preselected predictors.',flush=True)
    p=load_prior(d,M2/'restricted/paired_oof_predictions.csv',{'M0':M0,'M1':M1,'M2':M2})
    p['M3']=fit_m3(d,OUT,M1/'restricted/inner_split_manifest.csv')
    result=evaluate(d,p,OUT);check_previous_metrics(OUT,M2)
    print(json.dumps({'primary':result},ensure_ascii=False),flush=True)
    sensitivities=[]
    for name,mask,expected in [('exclude_batch3',~prov.batch3_comment,212),
                              ('both_diagnoses_90d',prov.both_diagnoses_concordant_90d,285)]:
        sub=d[mask].reset_index(drop=True);assert len(sub)==expected
        dest=OUT/'sensitivity'/name;old1=M1/'sensitivity'/name;old2=M2/'sensitivity'/name
        print(f'Fitting matched sensitivity {name}, n={len(sub)}.',flush=True)
        q=load_prior(sub,old2/'restricted/paired_oof_predictions.csv',{'M0':old1/'M0','M1':old1/'M1','M2':old2})
        q['M3']=fit_m3(sub,dest,old1/'M1/restricted/inner_split_manifest.csv')
        s=evaluate(sub,q,dest,full=False);check_previous_metrics(dest,old2)
        item={'analysis':name,'n':s['n'],'CN':s['CN'],'MCI':s['MCI'],
              **{n+'_auc':s['metrics'][n]['roc_auc'] for n in NAMES}}
        for contrast in s['auc_differences']:
            for k,outname in [('delta','delta'),('conditional_ci_low','low'),('conditional_ci_high','high')]:
                item[contrast['comparison']+'_'+outname]=contrast[k]
        sensitivities.append(item)
    save(pd.DataFrame(sensitivities),OUT/'sensitivity_summary.csv')
    values=d[BLOOD+['SUMMARY_SUVR']].copy();values[BLOOD]=np.log2(values[BLOOD])
    save(values.corr().reset_index(names='feature'),OUT/'blood_pet_correlations.csv')
    coefs=pd.read_csv(OUT/'coefficients_by_fold.csv')
    save(coefs.groupby('feature').agg(mean_coefficient=('coefficient','mean'),min_coefficient=('coefficient','min'),
         max_coefficient=('coefficient','max'),positive_folds=('coefficient',lambda s:int(s.gt(0).sum()))).reset_index(),OUT/'coefficient_stability.csv')
    assert all(sha(path)==digest for path,digest in prior_hashes.items())
    checks={'same_293_patients_labels_outer_folds':True,'identical_inner_splits_to_M1':True,
        'raw_blood_and_PET_ID_dates_values_QC_verified':True,'eight_whitelisted_predictors_only':True,
        'all_scalers_fit_within_training':True,'no_subject_overlap':True,'one_held_out_prediction_each':True,
        'all_fits_converged':True,'manual_AUC_and_probabilities_verified':True,'saved_models_reproduce_predictions':True,
        'M0_M1_M2_predictions_metrics_and_intervals_reproduced':True,
        'sensitivity_comparators_previously_refit_on_identical_subsets':True,'prior_outputs_unchanged':True}
    write_json(checks,OUT/'validation_checks.json')
    versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,
              'scikit-learn':sklearn.__version__,'joblib':joblib.__version__}
    write_json(versions,OUT/'runtime_versions.json')
    write_json({'status':'completed_internal_cross_validation','primary':result,'sensitivities':sensitivities,'validation':checks,
       'limits':['No external or site-disjoint validation','Bootstrap conditional on fixed OOF predictions, not full refit uncertainty',
                 'One global PET metric; no ROI/image CNN evaluated','Selected complete-case cohort; diagnosis-date sensitivity pending']},OUT/'M3_results.json')
    for f in [Path(__file__),Path(__file__).with_name('run_m1.py')]:shutil.copy2(f,OUT/f.name)
    print(json.dumps({'completed':str(OUT),'sensitivities':sensitivities},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
