"""M1: prespecified blood + demographic model and paired comparison with saved M0.

No PET predictors, imputation, feature search, threshold tuning or outlier deletion.
All processing and tuning are nested inside the fixed patient-level outer folds.
"""
from pathlib import Path
import argparse
import hashlib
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
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, confusion_matrix, f1_score, brier_score_loss, log_loss,
    roc_curve, precision_recall_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer

SEED = 20261106
DEMO = ['age_at_blood_years_approx','sex_female','education_years']
CONT = ['age_at_blood_years_approx','education_years']
BLOOD = ['pT217_F','AB42_AB40_F','NfL_F','GFAP_F']
FEATURES = DEMO+BLOOD


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(d, p): d.to_csv(p,index=False,encoding='utf-8-sig')
def write_json(d, p): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False))


def metrics(y,p):
    pred=np.asarray(p)>=.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'roc_auc':roc_auc_score(y,p),'accuracy':accuracy_score(y,pred),
        'balanced_accuracy':balanced_accuracy_score(y,pred),'sensitivity_MCI':tp/(tp+fn),
        'specificity_CN':tn/(tn+fp),'f1_MCI':f1_score(y,pred,zero_division=0),
        'average_precision':average_precision_score(y,p),'brier_score':brier_score_loss(y,p),
        'log_loss':log_loss(y,p,labels=[0,1])}


def fit_cv(d,model_name,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'restricted').mkdir(exist_ok=True)
    use_blood=model_name=='M1'
    features=FEATURES if use_blood else DEMO
    X=d[features];y=d.target_mci.to_numpy()
    probabilities=np.full(len(d),np.nan); coverage=np.zeros(len(d),int)
    folds=[];tuning=[];coefficients=[];splits=[];scalers=[]
    for fold in sorted(d.outer_fold.unique()):
        tr=np.flatnonzero(d.outer_fold.ne(fold));te=np.flatnonzero(d.outer_fold.eq(fold))
        assert set(d.iloc[tr].RID).isdisjoint(d.iloc[te].RID)
        inner=list(StratifiedKFold(3,shuffle=True,random_state=SEED+int(fold)).split(X.iloc[tr],y[tr]))
        for j,(it,iv) in enumerate(inner,1):
            assert set(tr[it]).isdisjoint(te) and set(tr[iv]).isdisjoint(te)
            for role,idx in [('train',tr[it]),('validation',tr[iv])]:
                splits.extend({'outer_fold':int(fold),'inner_fold':j,'role':role,'RID':int(d.iloc[i].RID)} for i in idx)
        transformers=[('demographics',StandardScaler(),CONT),('sex','passthrough',['sex_female'])]
        transformed_names=CONT+['sex_female']
        if use_blood:
            transformers.append(('blood',Pipeline([
                ('log2',FunctionTransformer(np.log2,feature_names_out='one-to-one')),
                ('scale',StandardScaler())]),BLOOD))
            transformed_names+=BLOOD
        pipe=Pipeline([('preprocess',ColumnTransformer(transformers,remainder='drop')),
            ('classifier',LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,tol=1e-8,
                                             class_weight=None,random_state=SEED))])
        search=GridSearchCV(pipe,{'classifier__C':[.1,1.,10.]},scoring='roc_auc',cv=inner,
                            n_jobs=1,refit=True,error_score='raise',return_train_score=False)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            search.fit(X.iloc[tr],y[tr])
        model=search.best_estimator_
        probabilities[te]=model.predict_proba(X.iloc[te])[:,1];coverage[te]+=1
        scaler=model['preprocess'].named_transformers_['demographics']
        np.testing.assert_allclose(scaler.mean_,X.iloc[tr][CONT].mean())
        np.testing.assert_allclose(scaler.var_,X.iloc[tr][CONT].var(ddof=0))
        for k,f in enumerate(CONT):
            scalers.append({'fold':int(fold),'feature':f,'scale_type':'raw','train_mean':scaler.mean_[k],
                            'train_sd':scaler.scale_[k],'train_n':len(tr)})
        if use_blood:
            scaler=model['preprocess'].named_transformers_['blood']['scale']
            z=np.log2(X.iloc[tr][BLOOD])
            np.testing.assert_allclose(scaler.mean_,z.mean())
            np.testing.assert_allclose(scaler.var_,z.var(ddof=0))
            for k,f in enumerate(BLOOD):
                scalers.append({'fold':int(fold),'feature':f,'scale_type':'log2','train_mean':scaler.mean_[k],
                                'train_sd':scaler.scale_[k],'train_n':len(tr)})
        clf=model['classifier']
        assert clf.n_features_in_==len(features) and clf.n_iter_.max()<2000
        z=model['preprocess'].transform(X.iloc[te])
        manual=1/(1+np.exp(-(z@clf.coef_[0]+clf.intercept_[0])))
        np.testing.assert_allclose(manual,probabilities[te],atol=1e-12)
        dest=out/'restricted'/f'{model_name}_fold_{fold}.joblib'
        joblib.dump(model,dest)
        np.testing.assert_allclose(joblib.load(dest).predict_proba(X.iloc[te])[:,1],probabilities[te])
        folds.append({'model':model_name,'fold':int(fold),'train_n':len(tr),'test_n':len(te),
                      'test_CN':int(sum(y[te]==0)),'test_MCI':int(sum(y[te]==1)),
                      'selected_C':search.best_params_['classifier__C'],
                      'selected_inner_mean_auc':search.best_score_,**metrics(y[te],probabilities[te])})
        for row in pd.DataFrame(search.cv_results_).to_dict('records'):
            tuning.append({'fold':int(fold),'C':row['param_classifier__C'],
                           'inner_mean_auc':row['mean_test_score'],'inner_sd_auc':row['std_test_score'],
                           'rank':int(row['rank_test_score'])})
        for f,coef in zip(transformed_names,clf.coef_[0]):
            coefficients.append({'fold':int(fold),'feature':f,'coefficient':float(coef),
                'odds_ratio':float(np.exp(coef)),
                'unit':'female versus male' if f=='sex_female' else 'one training SD of '+('log2 value' if f in BLOOD else 'value'),
                'interpretation':'regularized conditional association; not causal, not a significance test'})
    assert np.isfinite(probabilities).all() and (coverage==1).all()
    assert ((probabilities>0)&(probabilities<1)).all()
    pos=probabilities[y==1];neg=probabilities[y==0]
    auc_manual=((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))
    assert np.isclose(auc_manual,roc_auc_score(y,probabilities))
    save(pd.DataFrame(folds),out/f'{model_name}_fold_metrics.csv')
    save(pd.DataFrame(tuning),out/'inner_cv_tuning.csv')
    save(pd.DataFrame(coefficients),out/'coefficients_by_fold.csv')
    save(pd.DataFrame(scalers),out/'scaler_audit.csv')
    save(pd.DataFrame(splits),out/'restricted/inner_split_manifest.csv')
    save(d[['RID','target_mci','outer_fold']+features],out/'restricted/input_snapshot.csv')
    return probabilities,pd.DataFrame(folds),pd.DataFrame(coefficients)


def paired_evaluation(d,p0,p1,out,repetitions,full_metrics=True):
    y=d.target_mci.to_numpy()
    m0=metrics(y,p0);m1=metrics(y,p1)
    names=list(m0) if full_metrics else ['roc_auc','balanced_accuracy','brier_score']
    rng=np.random.default_rng(SEED+1000)
    indices=[np.flatnonzero(y==label) for label in [0,1]]
    b0=[];b1=[]
    for _ in range(repetitions):
        ii=np.concatenate([rng.choice(ids,len(ids),replace=True) for ids in indices])
        if full_metrics:
            a,b=metrics(y[ii],p0[ii]),metrics(y[ii],p1[ii])
        else:
            def short(p):return {'roc_auc':roc_auc_score(y[ii],p[ii]),
                'balanced_accuracy':balanced_accuracy_score(y[ii],p[ii]>=.5),
                'brier_score':brier_score_loss(y[ii],p[ii])}
            a,b=short(p0),short(p1)
        b0.append([a[k] for k in names]);b1.append([b[k] for k in names])
    b0=np.array(b0);b1=np.array(b1)
    rows=[]
    for k,name in enumerate(names):
        l0,h0=np.quantile(b0[:,k],[.025,.975]);l1,h1=np.quantile(b1[:,k],[.025,.975])
        ld,hd=np.quantile(b1[:,k]-b0[:,k],[.025,.975])
        rows.append({'metric':name,'M0':m0[name],'M1':m1[name],'M0_ci_low':l0,'M0_ci_high':h0,
                     'M1_ci_low':l1,'M1_ci_high':h1,'delta_M1_minus_M0':m1[name]-m0[name],
                     'delta_ci_low':ld,'delta_ci_high':hd})
    comparisons=pd.DataFrame(rows);save(comparisons,out/'M0_vs_M1_metrics.csv')
    paired=d[['RID','target_mci','outer_fold']].copy()
    paired['p_MCI_M0']=p0;paired['p_MCI_M1']=p1
    paired['prediction_M0']=(p0>=.5).astype(int);paired['prediction_M1']=(p1>=.5).astype(int)
    paired['M0_correct']=paired.prediction_M0.eq(paired.target_mci)
    paired['M1_correct']=paired.prediction_M1.eq(paired.target_mci)
    paired['probability_change_M1_minus_M0']=p1-p0
    save(paired,out/'restricted/paired_oof_predictions.csv')
    transitions=paired.groupby(['target_mci','prediction_M0','prediction_M1']).size().reset_index(name='n')
    save(transitions,out/'prediction_transitions.csv')
    cms={name:confusion_matrix(y,p>=.5,labels=[0,1]).tolist() for name,p in [('M0',p0),('M1',p1)]}
    result={'n':len(d),'CN':int(sum(y==0)),'MCI':int(sum(y==1)),
            'M0':m0,'M1':m1,'confusion_matrices_actual_rows_predicted_columns':cms,
            'M0_wrong_M1_right':int((~paired.M0_correct & paired.M1_correct).sum()),
            'M0_right_M1_wrong':int((paired.M0_correct & ~paired.M1_correct).sum()),
            'conditional_delta_auc_interval':comparisons.iloc[0][['delta_ci_low','delta_ci_high']].tolist()}
    write_json(result,out/'comparison_results.json')
    return result,comparisons,paired


def main(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'restricted').mkdir(exist_ok=True)
    project=args.project;previous=args.m0
    data_path=project/'restricted/model_matrix_293.csv'
    d=pd.read_csv(data_path).sort_values('RID').reset_index(drop=True)
    old=pd.read_csv(previous/'restricted/M0_input_snapshot.csv').sort_values('RID').reset_index(drop=True)
    manifest=pd.read_csv(project/'restricted/fixed_outer_folds.csv').sort_values('RID').reset_index(drop=True)
    old_config=json.loads((previous/'run_config.json').read_text())
    assert sha(data_path)==old_config['source_hashes']['data']
    assert d[['RID','target_mci','outer_fold']+DEMO].equals(old)
    assert d[['RID','target_mci','outer_fold']].equals(manifest)
    assert len(d)==293 and d.RID.is_unique and d.target_mci.value_counts().to_dict()=={0:190,1:103}
    assert np.isfinite(d[FEATURES]).all().all() and d[BLOOD].gt(0).all().all()
    plan=json.loads((project/'analysis_plan_v01.json').read_text())
    assert plan['models']['M1_blood']==FEATURES
    prov=pd.read_csv(project/'restricted/cohort_293_with_provenance.csv').sort_values('RID').reset_index(drop=True)
    assert prov.RID.equals(d.RID)
    np.testing.assert_allclose(prov[FEATURES],d[FEATURES])
    raw_path=next(args.raw.glob('UPENN_PLASMA_FUJIREBIO*.csv'))
    raw=pd.read_csv(raw_path)
    sourced=raw.iloc[(prov.blood_source_row-2).astype(int)].reset_index(drop=True)
    assert sourced.RID.equals(prov.RID)
    np.testing.assert_allclose(sourced[BLOOD],d[BLOOD])
    config={'model':'M1','date':'2026-11-06','status':'prespecified_before_fit',
        'n':293,'features':FEATURES,'blood_platform':'Fujirebio','target':{'CN':0,'MCI':1},
        'estimator':'L2 regularized logistic regression','C_grid':[.1,1.,10.],
        'inner_cv':'3-fold stratified, seed 20261106 + outer fold',
        'outer_cv':'same existing five patient folds as M0; no new split',
        'preprocessing':'log2 four positive blood values; scale log-blood, age and education within each training fold; sex passthrough',
        'class_weight':None,'threshold':.5,'imputation':False,'outlier_deletion':False,
        'bootstrap':{'replicates':args.bootstrap,'seed':SEED+1000,
            'method':'paired patient-level resampling stratified by true class; fixed OOF predictions; conditional uncertainty only'},
        'sensitivities':['exclude marked Batch3; refit BOTH M0 and M1','both diagnosis dates within90d and concordant; refit BOTH models'],
        'source_sha256':{'data':sha(data_path),'folds':sha(project/'restricted/fixed_outer_folds.csv'),
            'provenance':sha(project/'restricted/cohort_293_with_provenance.csv'),'blood_source':sha(raw_path),
            'M0_predictions':sha(previous/'restricted/M0_oof_predictions.csv'),'script':sha(Path(__file__))}}
    write_json(config,out/'run_config.json')
    print('Input verification passed; fitting prespecified M1.',flush=True)
    p1,folds,coefs=fit_cv(d,'M1',out)
    p0frame=pd.read_csv(previous/'restricted/M0_oof_predictions.csv').sort_values('RID').reset_index(drop=True)
    assert p0frame[['RID','target_mci','outer_fold']].equals(d[['RID','target_mci','outer_fold']])
    p0=p0frame.p_MCI_M0.to_numpy()
    for fold in range(1,6):
        ii=d.outer_fold.eq(fold)
        model=joblib.load(previous/'restricted'/f'M0_fold_{fold}.joblib')
        np.testing.assert_allclose(model.predict_proba(d.loc[ii,DEMO])[:,1],p0[ii],atol=1e-12)
    # Confirm inner partitions also match, beyond matching outer folds.
    old_inner=pd.read_csv(previous/'restricted/inner_split_manifest.csv')
    new_inner=pd.read_csv(out/'restricted/inner_split_manifest.csv')
    keys=['outer_fold','inner_fold','role','RID']
    assert old_inner.sort_values(keys).reset_index(drop=True).equals(new_inner.sort_values(keys).reset_index(drop=True))
    print('Primary fitting completed; calculating paired uncertainty.',flush=True)
    primary,comparison,paired=paired_evaluation(d,p0,p1,out,args.bootstrap)
    old_metrics=pd.read_csv(previous/'M0_metrics.csv').set_index('metric')
    for row in comparison.itertuples():
        assert np.isclose(row.M0,old_metrics.loc[row.metric,'estimate'])
        if args.bootstrap==old_config['bootstrap_replicates']:
            np.testing.assert_allclose([row.M0_ci_low,row.M0_ci_high],old_metrics.loc[row.metric,['conditional_ci_low','conditional_ci_high']].to_numpy(float))
    old_folds=pd.read_csv(previous/'M0_fold_metrics.csv')
    paired_folds=old_folds[['fold','roc_auc']].merge(folds[['fold','roc_auc']],on='fold',suffixes=('_M0','_M1'),validate='one_to_one')
    paired_folds['delta_auc']=paired_folds.roc_auc_M1-paired_folds.roc_auc_M0
    save(paired_folds,out/'paired_fold_auc.csv')
    print(json.dumps({'primary':primary,'fold_auc':paired_folds.to_dict('records')},ensure_ascii=False),flush=True)
    sensitivities=[]
    for name,mask,expected in [('exclude_batch3',~prov.batch3_comment,212),
                              ('both_diagnoses_90d',prov.both_diagnoses_concordant_90d,285)]:
        sub=d[mask].reset_index(drop=True);assert len(sub)==expected
        dest=out/'sensitivity'/name;(dest/'restricted').mkdir(parents=True,exist_ok=True)
        print(f'Running sensitivity {name}: n={len(sub)}; refitting both models.',flush=True)
        q0,_,_=fit_cv(sub,'M0',dest/'M0')
        q1,_,_=fit_cv(sub,'M1',dest/'M1')
        results,comp,_=paired_evaluation(sub,q0,q1,dest,args.bootstrap,full_metrics=False)
        sensitivities.append({'analysis':name,'n':len(sub),'CN':results['CN'],'MCI':results['MCI'],
            'M0_auc':results['M0']['roc_auc'],'M1_auc':results['M1']['roc_auc'],
            'delta_auc':results['M1']['roc_auc']-results['M0']['roc_auc'],
            'delta_ci_low':results['conditional_delta_auc_interval'][0],
            'delta_ci_high':results['conditional_delta_auc_interval'][1],
            'M1_sensitivity':results['M1']['sensitivity_MCI'],'M1_specificity':results['M1']['specificity_CN']})
    save(pd.DataFrame(sensitivities),out/'sensitivity_summary.csv')
    descriptions=[]
    for label,g in d.groupby('target_mci'):
        for f in BLOOD:
            descriptions.append({'group':'MCI' if label else 'CN','feature':f,'n':len(g),'median':g[f].median(),
                'q25':g[f].quantile(.25),'q75':g[f].quantile(.75),'min':g[f].min(),'max':g[f].max()})
    save(pd.DataFrame(descriptions),out/'blood_descriptives.csv')
    coef_summary=coefs.groupby('feature').agg(mean_coefficient=('coefficient','mean'),
        min_coefficient=('coefficient','min'),max_coefficient=('coefficient','max'),
        positive_folds=('coefficient',lambda s:int(s.gt(0).sum()))).reset_index()
    save(coef_summary,out/'coefficient_stability.csv')
    save(d[BLOOD].apply(np.log2).corr().reset_index(names='feature'),out/'log_blood_correlations.csv')
    checks={'same_input_hash_as_M0':True,'same_patients_labels_and_outer_folds':True,
        'same_inner_splits_as_M0':True,'blood_rows_match_original_source':True,
        'exactly_seven_whitelisted_predictors':True,'positive_blood_values':True,
        'no_outlier_deletion_or_imputation':True,'training_only_scalers_verified':True,
        'one_held_out_prediction_per_person':True,'no_train_test_overlap':True,
        'saved_M0_predictions_reproduced':True,'saved_M1_predictions_reproduced':True,
        'manual_auc_and_probability_checks_passed':True,'M0_metrics_and_bootstrap_reproduced':True,
        'all_fits_converged':True,'sensitivity_models_refit_on_identical_subsets':True}
    write_json(checks,out/'validation_checks.json')
    versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
              'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'joblib':joblib.__version__}
    write_json(versions,out/'runtime_versions.json')
    results={'status':'completed_internal_cross_validation','primary':primary,
        'fold_auc_M1_mean':float(folds.roc_auc.mean()),'fold_auc_M1_sd':float(folds.roc_auc.std()),
        'sensitivities':sensitivities,'validation':checks,
        'limits':['No external validation','Intervals condition on fixed OOF predictions; no full refitting bootstrap',
                  'Site-disjoint validation and registry-date sensitivity not yet performed',
                  'Table-paired complete-case cohort; image-level availability still pending']}
    write_json(results,out/'M1_results.json')
    shutil.copy2(Path(__file__),out/'run_m1.py')
    print('M1 and both planned sensitivity analyses completed and verified.',flush=True)
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path('outputs/FBP_ADNI4_Project_v01'))
    parser.add_argument('--m0',type=Path,default=Path('outputs/M0_Demographics_v01'))
    parser.add_argument('--raw',type=Path,default=Path('database'))
    parser.add_argument('--output',type=Path,default=Path('outputs/M1_Blood_v01'))
    parser.add_argument('--bootstrap',type=int,default=2000)
    main(parser.parse_args())
