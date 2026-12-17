"""Fixed four-region exploratory follow-up: M2R and M3R nested CV."""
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
OUT=Path('outputs/Regional_PET_LR_v01')
PROJECT=Path('outputs/FBP_ADNI4_Project_v01')
PREVIOUS=Path('outputs/M3_Fusion_v01')
KEYS=['RID','target_mci','outer_fold']
REGIONS=['PET_FRONTAL_SUVR','PET_CINGULATE_SUVR','PET_PARIETAL_SUVR','PET_TEMPORAL_SUVR']
MODELS={'M2R':DEMO+REGIONS,'M3R':DEMO+BLOOD+REGIONS}
NAMES=['M1','M2','M3','M2R','M3R']
CONTRASTS=[('M3R','M3'),('M3R','M1'),('M2R','M2')]


def fit(d,name,out,reference_inner):
    (out/'restricted').mkdir(parents=True,exist_ok=True)
    features=MODELS[name];X=d[features];y=d.target_mci.to_numpy()
    blood=BLOOD if name=='M3R' else []
    continuous=['age_at_blood_years_approx','education_years']+REGIONS
    ordered=continuous+['sex_female']+blood
    probs=np.full(len(d),np.nan);coverage=np.zeros(len(d),int)
    folds=[];tuning=[];coefficients=[];splits=[];scalers=[]
    for fold in range(1,6):
        tr=np.flatnonzero(d.outer_fold.ne(fold));te=np.flatnonzero(d.outer_fold.eq(fold))
        assert set(d.iloc[tr].RID).isdisjoint(d.iloc[te].RID)
        inner=list(StratifiedKFold(3,shuffle=True,random_state=SEED+fold).split(X.iloc[tr],y[tr]))
        for j,(it,iv) in enumerate(inner,1):
            assert set(tr[it]).isdisjoint(te) and set(tr[iv]).isdisjoint(te)
            for role,idx in [('train',tr[it]),('validation',tr[iv])]:
                splits.extend({'outer_fold':fold,'inner_fold':j,'role':role,'RID':int(d.iloc[i].RID)} for i in idx)
        transformers=[('continuous',StandardScaler(),continuous),('sex','passthrough',['sex_female'])]
        if blood:
            transformers.append(('blood',Pipeline([('log2',FunctionTransformer(np.log2,feature_names_out='one-to-one')),
                                                   ('scale',StandardScaler())]),blood))
        pipe=Pipeline([('preprocess',ColumnTransformer(transformers,remainder='drop')),
                       ('classifier',LogisticRegression(solver='lbfgs',max_iter=2000,tol=1e-8,class_weight=None,random_state=SEED))])
        search=GridSearchCV(pipe,{'classifier__C':[.1,1.,10.]},scoring='roc_auc',cv=inner,n_jobs=1,refit=True,error_score='raise')
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            search.fit(X.iloc[tr],y[tr])
        model=search.best_estimator_;probs[te]=model.predict_proba(X.iloc[te])[:,1];coverage[te]+=1
        for block,cols in [('continuous',continuous)]+([('blood',blood)] if blood else []):
            scaler=model['preprocess'].named_transformers_[block];values=X.iloc[tr][cols]
            if block=='blood':scaler=scaler['scale'];values=np.log2(values)
            np.testing.assert_allclose(scaler.mean_,values.mean());np.testing.assert_allclose(scaler.var_,values.var(ddof=0))
            for k,f in enumerate(cols):
                scalers.append({'fold':fold,'feature':f,'scale_type':'log2' if block=='blood' else 'raw',
                                'train_mean':scaler.mean_[k],'train_sd':scaler.scale_[k],'train_n':len(tr)})
        clf=model['classifier'];assert clf.n_features_in_==len(features) and clf.n_iter_.max()<2000
        z=model['preprocess'].transform(X.iloc[te])
        np.testing.assert_allclose(1/(1+np.exp(-(z@clf.coef_[0]+clf.intercept_[0]))),probs[te],atol=1e-12)
        dest=out/'restricted'/f'{name}_fold_{fold}.joblib';joblib.dump(model,dest)
        np.testing.assert_allclose(joblib.load(dest).predict_proba(X.iloc[te])[:,1],probs[te])
        folds.append({'fold':fold,'train_n':len(tr),'test_n':len(te),'test_CN':int(sum(y[te]==0)),
            'test_MCI':int(sum(y[te]==1)),'selected_C':search.best_params_['classifier__C'],
            'inner_mean_auc':search.best_score_,**metrics(y[te],probs[te])})
        for row in pd.DataFrame(search.cv_results_).to_dict('records'):
            tuning.append({'fold':fold,'C':row['param_classifier__C'],'inner_mean_auc':row['mean_test_score'],
                           'inner_sd_auc':row['std_test_score'],'rank':int(row['rank_test_score'])})
        for f,coef in zip(ordered,clf.coef_[0]):
            coefficients.append({'fold':fold,'feature':f,'coefficient':float(coef),'odds_ratio':float(np.exp(coef)),
                'unit':'female vs male' if f=='sex_female' else 'one training SD of '+('log2 value' if f in blood else 'raw value'),
                'interpretation':'regularized conditional association; correlated regional predictors; no causal interpretation'})
    assert np.isfinite(probs).all() and (coverage==1).all()
    pos=probs[y==1];neg=probs[y==0]
    np.testing.assert_allclose(roc_auc_score(y,probs),((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))
    split=pd.DataFrame(splits);k=['outer_fold','inner_fold','role','RID']
    assert split.sort_values(k).reset_index(drop=True).equals(pd.read_csv(reference_inner).sort_values(k).reset_index(drop=True))
    save(split,out/'restricted/inner_split_manifest.csv');save(d[KEYS+features],out/'restricted/input_snapshot.csv')
    save(pd.DataFrame(folds),out/'fold_metrics.csv');save(pd.DataFrame(tuning),out/'inner_cv_tuning.csv')
    save(pd.DataFrame(coefficients),out/'coefficients_by_fold.csv');save(pd.DataFrame(scalers),out/'scaler_audit.csv')
    return probs


def load_previous(d,previous,sensitivity=None):
    old=pd.read_csv(previous/'restricted/paired_oof_predictions.csv').sort_values('RID').reset_index(drop=True)
    assert d[KEYS].equals(old[KEYS])
    paths={'M1':Path('outputs/M1_Blood_v01'),'M2':Path('outputs/M2_PET_v01'),'M3':PREVIOUS}
    if sensitivity:
        paths={name:path/'sensitivity'/sensitivity/('M1' if name=='M1' else '') for name,path in paths.items()}
    features={'M1':DEMO+BLOOD,'M2':DEMO+['SUMMARY_SUVR'],'M3':DEMO+BLOOD+['SUMMARY_SUVR']}
    for name in ['M1','M2','M3']:
        for f in range(1,6):
            ix=d.outer_fold.eq(f);model=joblib.load(paths[name]/'restricted'/f'{name}_fold_{f}.joblib')
            np.testing.assert_allclose(model.predict_proba(d.loc[ix,features[name]])[:,1],old.loc[ix,'p_MCI_'+name],atol=1e-12)
    return {name:old['p_MCI_'+name].to_numpy() for name in ['M1','M2','M3']}


def evaluate(d,p,out,previous,full=True):
    (out/'restricted').mkdir(parents=True,exist_ok=True)
    y=d.target_mci.to_numpy();overall={n:metrics(y,p[n]) for n in NAMES}
    fields=list(overall['M1']) if full else ['roc_auc','balanced_accuracy','brier_score']
    def calculate(yy,pp):
        if full:return metrics(yy,pp)
        return {'roc_auc':roc_auc_score(yy,pp),'balanced_accuracy':balanced_accuracy_score(yy,pp>=.5),
                'brier_score':brier_score_loss(yy,pp)}
    rng=np.random.default_rng(SEED+1000);groups=[np.flatnonzero(y==k) for k in [0,1]]
    boot=np.empty((2000,len(NAMES),len(fields)))
    for b in range(2000):
        ids=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        for j,n in enumerate(NAMES):
            values=calculate(y[ids],p[n][ids]);boot[b,j,:]=[values[k] for k in fields]
        if b in [499,999,1499]:print(f'{out.name}: paired bootstrap {b+1}/2000',flush=True)
    estimates=[];differences=[]
    for k,field in enumerate(fields):
        for j,n in enumerate(NAMES):
            lo,hi=np.quantile(boot[:,j,k],[.025,.975])
            estimates.append({'model':n,'metric':field,'estimate':overall[n][field],
                              'conditional_ci_low':lo,'conditional_ci_high':hi})
        for a,b in CONTRASTS:
            lo,hi=np.quantile(boot[:,NAMES.index(a),k]-boot[:,NAMES.index(b),k],[.025,.975])
            differences.append({'comparison':a+'_minus_'+b,'metric':field,'delta':overall[a][field]-overall[b][field],
                                'conditional_ci_low':lo,'conditional_ci_high':hi})
    estimates=pd.DataFrame(estimates);differences=pd.DataFrame(differences)
    save(estimates,out/'model_metrics.csv');save(differences,out/'paired_differences.csv')
    old=pd.read_csv(previous/'model_metrics.csv');old=old[old.model.isin(['M1','M2','M3'])]
    joined=estimates.merge(old,on=['model','metric'],validate='one_to_one',suffixes=('_now','_old'))
    assert len(joined)==len(old)
    for field in ['estimate','conditional_ci_low','conditional_ci_high']:
        np.testing.assert_allclose(joined[field+'_now'],joined[field+'_old'],atol=1e-12)
    paired=d[KEYS].copy()
    for n in NAMES:paired['p_MCI_'+n]=p[n];paired['prediction_'+n]=(p[n]>=.5).astype(int)
    save(paired,out/'restricted/paired_oof_predictions.csv')
    folds=[]
    for f in range(1,6):
        mask=d.outer_fold.eq(f).to_numpy();row={'fold':f}
        row.update({n+'_auc':roc_auc_score(y[mask],p[n][mask]) for n in NAMES})
        row.update({a+'_minus_'+b:row[a+'_auc']-row[b+'_auc'] for a,b in CONTRASTS});folds.append(row)
    save(pd.DataFrame(folds),out/'paired_fold_auc.csv')
    transitions=[]
    for a,b in CONTRASTS:
        for label in [0,1]:
            g=y==label;before=p[b]>=.5;after=p[a]>=.5
            transitions.append({'comparison':a+'_minus_'+b,'class':'MCI' if label else 'CN',
                'previous_wrong_new_right':int((g&(before!=y)&(after==y)).sum()),
                'previous_right_new_wrong':int((g&(before==y)&(after!=y)).sum())})
    save(pd.DataFrame(transitions),out/'prediction_transitions.csv')
    result={'n':len(d),'CN':int(sum(y==0)),'MCI':int(sum(y==1)),'metrics':overall,
            'confusion_matrices':{n:confusion_matrix(y,p[n]>=.5,labels=[0,1]).tolist() for n in NAMES},
            'auc_differences':differences[differences.metric.eq('roc_auc')].to_dict('records'),'fold_auc':folds}
    write_json(result,out/'comparison_results.json')
    return result


def main():
    planpath=OUT/'regional_analysis_plan.json';plan=json.loads(planpath.read_text())
    assert plan['models']==MODELS
    dpath=OUT/'restricted/regional_model_matrix_293.csv'
    d=pd.read_csv(dpath).sort_values('RID').reset_index(drop=True)
    prov=pd.read_csv(PROJECT/'restricted/cohort_293_with_provenance.csv').sort_values('RID').reset_index(drop=True)
    original=pd.read_csv(PROJECT/'restricted/model_matrix_293.csv').sort_values('RID').reset_index(drop=True)
    assert len(d)==293 and d.RID.is_unique and d.target_mci.value_counts().to_dict()=={0:190,1:103}
    assert d[keys:=KEYS].equals(original[keys]) and d.RID.equals(prov.RID)
    assert d[KEYS].equals(pd.read_csv(PROJECT/'restricted/fixed_outer_folds.csv').sort_values('RID').reset_index(drop=True))
    for col in original.columns:
        if original[col].dtype.kind in 'biufc':np.testing.assert_allclose(d[col],original[col])
        else:assert d[col].equals(original[col])
    assert np.isfinite(d[MODELS['M3R']]).all().all() and d[REGIONS+BLOOD].gt(0).all().all()
    rawpath=next(Path('database').glob('UCBERKELEY_AMY_*.csv'))
    assert sha(rawpath)==plan['hashes']['raw_pet']
    assert sha(PROJECT/'restricted/model_matrix_293.csv')==plan['hashes']['model_matrix']
    assert sha(PROJECT/'restricted/fixed_outer_folds.csv')==plan['hashes']['folds']
    assert sha(PREVIOUS/'restricted/paired_oof_predictions.csv')==plan['hashes']['M3_predictions']
    raw=pd.read_csv(rawpath,low_memory=False).iloc[(pd.to_numeric(prov.pet_source_rows)-2).astype(int)].reset_index(drop=True)
    assert raw.RID.equals(d.RID) and raw.LONIUID.astype(str).equals(prov.LONIUID.astype(str))
    assert raw.SCANDATE.equals(prov.pet_date) and raw.TRACER.eq('FBP').all() and raw.qc_flag.eq(2).all()
    for group,rois in plan['feature_definition'].items():
        suvr=raw[['CTX_'+r+'_SUVR' for r in rois]].to_numpy(float)
        vol=raw[['CTX_'+r+'_VOLUME' for r in rois]].to_numpy(float)
        np.testing.assert_allclose((suvr*vol).sum(axis=1)/vol.sum(axis=1),d['PET_'+group+'_SUVR'])
    priorhash={str(p):sha(p) for folder in [Path('outputs/M1_Blood_v01'),Path('outputs/M2_PET_v01'),PREVIOUS]
               for p in folder.rglob('*') if p.is_file()}
    write_json({'status':'before_fit','date':'2026-11-06','models':MODELS,'plan_sha256':sha(planpath),
                'input_sha256':sha(dpath),'script_sha256':sha(__file__),'helper_sha256':sha(Path(__file__).with_name('run_m1.py')),
                'C_grid':[.1,1.,10.],'threshold':.5,'class_weight':None,'bootstrap_replicates':2000,
                'exploratory_after_M3_results':True},OUT/'run_config.json')
    p=load_previous(d,PREVIOUS)
    for name in MODELS:
        print('Fitting '+name+' with fixed patient/inner folds.',flush=True)
        p[name]=fit(d,name,OUT/name,PREVIOUS/'restricted/inner_split_manifest.csv')
    print(json.dumps({'preliminary_auc':{n:roc_auc_score(d.target_mci,p[n]) for n in NAMES}}),flush=True)
    result=evaluate(d,p,OUT,PREVIOUS)
    print(json.dumps({'primary':result},ensure_ascii=False),flush=True)
    sensitivities=[]
    apparent_improvement=any(x['delta']>0 for x in result['auc_differences'])
    if apparent_improvement:
        for name,mask,expected in [('exclude_batch3',~prov.batch3_comment,212),
                                  ('both_diagnoses_90d',prov.both_diagnoses_concordant_90d,285)]:
            sub=d[mask].reset_index(drop=True);assert len(sub)==expected
            dest=OUT/'sensitivity'/name;old=PREVIOUS/'sensitivity'/name
            print(f'Refitting both regional models in {name}, n={len(sub)}.',flush=True)
            q=load_previous(sub,old,name)
            for model in MODELS:q[model]=fit(sub,model,dest/model,old/'restricted/inner_split_manifest.csv')
            s=evaluate(sub,q,dest,old,full=False)
            item={'analysis':name,'n':len(sub),**{model+'_auc':s['metrics'][model]['roc_auc'] for model in NAMES}}
            for x in s['auc_differences']:
                for k,field in [('delta','delta'),('conditional_ci_low','low'),('conditional_ci_high','high')]:item[x['comparison']+'_'+field]=x[k]
            sensitivities.append(item)
    save(pd.DataFrame(sensitivities),OUT/'sensitivity_summary.csv')
    coefs=[]
    for model in MODELS:
        c=pd.read_csv(OUT/model/'coefficients_by_fold.csv');c['model']=model;coefs.append(c)
    c=pd.concat(coefs)
    save(c.groupby(['model','feature']).agg(mean_coefficient=('coefficient','mean'),min_coefficient=('coefficient','min'),
        max_coefficient=('coefficient','max'),positive_folds=('coefficient',lambda s:int(s.gt(0).sum()))).reset_index(),OUT/'coefficient_stability.csv')
    assert all(sha(path)==digest for path,digest in priorhash.items())
    checks={'same_293_patients_labels_outer_folds':True,'same_inner_partitions':True,'regional_values_reconstructed_from_raw_scans':True,
        'fixed_7_and_11_predictors':True,'training_only_preprocessing':True,'one_held_out_prediction_per_patient':True,
        'no_subject_overlap':True,'all_fits_converged':True,'manual_probability_and_AUC_checks':True,
        'saved_models_reproduce_predictions':True,'prior_predictions_metrics_and_intervals_reproduced':True,
        'earlier_model_outputs_unchanged':True,'sensitivity_triggered_as_planned':apparent_improvement}
    write_json(checks,OUT/'validation_checks.json')
    write_json({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
        'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'joblib':joblib.__version__},OUT/'runtime_versions.json')
    write_json({'status':'completed_exploratory_internal_cross_validation','primary':result,'sensitivities':sensitivities,
        'validation':checks,'limits':['Designed after M3 results; exploratory and adaptively evaluated on existing cohort',
        'Conditional fixed-OOF bootstrap intervals, not full refitting or site uncertainty; no multiplicity correction',
        'No external/site-disjoint validation','Four regional composites, not voxel-level imaging; correlated coefficients not mechanistic']},OUT/'regional_results.json')
    for f in [Path(__file__),Path(__file__).with_name('run_m1.py')]:shutil.copy2(f,OUT/f.name)
    print(json.dumps({'completed':str(OUT),'sensitivities':sensitivities},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
