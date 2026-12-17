"""Prespecified blood MLP, with refitted M0/M1 and leakage-safe nested CV.

Run from the project root: python scripts/run_m4.py
No PET predictors. No data-dependent feature selection. No full-cohort encoder fit.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import itertools
import json
import platform
import random
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from run_m1 import fit_cv, metrics, BLOOD, DEMO, CONT, SEED, save, write_json, sha

MAX_EPOCHS=200
PATIENCE=20
MIN_DELTA=1e-6
CONFIGS=list(itertools.product([.001,.0003],[.0001,.001]))
REPEAT_SEEDS=[SEED,SEED+1,SEED+2]


class BloodMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.blood_encoder=nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Dropout(.1),nn.Linear(16,8),nn.ReLU())
        self.classifier=nn.Sequential(nn.Linear(11,8),nn.ReLU(),nn.Dropout(.1),nn.Linear(8,1))

    def forward(self,x):
        z=self.blood_encoder(x[:,:4])
        return self.classifier(torch.cat([z,x[:,4:]],dim=1)).squeeze(1)


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def fit_preprocessor(d):
    b=StandardScaler().fit(np.log2(d[BLOOD]))
    g=StandardScaler().fit(d[CONT])
    np.testing.assert_allclose(b.mean_,np.log2(d[BLOOD]).mean())
    np.testing.assert_allclose(g.mean_,d[CONT].mean())
    return {'blood_mean':b.mean_.tolist(),'blood_scale':b.scale_.tolist(),
            'demo_mean':g.mean_.tolist(),'demo_scale':g.scale_.tolist(),
            'blood_fields':BLOOD,'demo_fields':DEMO,'fit_n':len(d),
            'fit_RIDs':d.RID.astype(int).tolist()}


def transform(d,p):
    blood=(np.log2(d[BLOOD].to_numpy())-p['blood_mean'])/p['blood_scale']
    dem=(d[CONT].to_numpy()-p['demo_mean'])/p['demo_scale']
    x=np.column_stack([blood,dem[:,0],d.sex_female.to_numpy(),dem[:,1]])
    assert x.shape==(len(d),7) and np.isfinite(x).all()
    return torch.from_numpy(x.astype(np.float32))


def predict(model,x):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(x)).numpy().astype(float)


def train_model(x,y,lr,wd,seed,epochs=MAX_EPOCHS,validation=None):
    # There is no outer-test argument. Early stopping receives inner validation only.
    set_seed(seed)
    model=BloodMLP()
    assert sum(p.numel() for p in model.parameters())==321
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    loss_fn=nn.BCEWithLogitsLoss()
    yt=torch.tensor(y,dtype=torch.float32)
    vy=None if validation is None else torch.tensor(validation[1],dtype=torch.float32)
    best=float('inf');best_epoch=0;best_state=None;stale=0;history=[]
    for epoch in range(1,epochs+1):
        model.train()
        order=torch.randperm(len(x))
        for idx in order.split(32):
            optim.zero_grad(set_to_none=True)
            loss=loss_fn(model(x[idx]),yt[idx])
            assert torch.isfinite(loss)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            optim.step()
        model.eval()
        with torch.no_grad():
            train_loss=float(loss_fn(model(x),yt))
            val_loss=None if validation is None else float(loss_fn(model(validation[0]),vy))
        history.append({'epoch':epoch,'train_loss':train_loss,'validation_loss':val_loss})
        if validation is not None:
            if val_loss < best-MIN_DELTA:
                best=val_loss;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
            else:
                stale+=1
            if stale>=PATIENCE:
                break
    if validation is not None:
        assert best_state is not None
        model.load_state_dict(best_state)
    else:
        best_epoch=epochs
    return model,history,best_epoch


def smoke_check(d):
    train=d[d.outer_fold.ne(1)].iloc[:64].copy()
    prep=fit_preprocessor(train);x=transform(train,prep);y=train.target_mci.to_numpy()
    a,ha,_=train_model(x,y,.001,.0001,17,epochs=3)
    b,hb,_=train_model(x,y,.001,.0001,17,epochs=3)
    np.testing.assert_array_equal(predict(a,x),predict(b,x))
    assert ha==hb
    z=x.numpy()
    for layer in [a.blood_encoder[0],a.blood_encoder[3]]:
        if layer is a.blood_encoder[0]: z=z[:,:4]
        z=np.maximum(z@layer.weight.detach().numpy().T+layer.bias.detach().numpy(),0)
    z=np.column_stack([z,x.numpy()[:,4:]])
    layer=a.classifier[0];z=np.maximum(z@layer.weight.detach().numpy().T+layer.bias.detach().numpy(),0)
    layer=a.classifier[3];logit=(z@layer.weight.detach().numpy().T+layer.bias.detach().numpy()).ravel()
    np.testing.assert_allclose(1/(1+np.exp(-logit)),predict(a,x),atol=1e-7)
    return {'deterministic_repeat_exact':True,'independent_numpy_forward_matches':True,'parameters':321}


def fit_m4(d,out,seeds):
    out.mkdir(parents=True,exist_ok=True);(out/'restricted').mkdir(exist_ok=True)
    probs={s:np.full(len(d),np.nan) for s in seeds}
    fold_rows=[];tuning=[];histories=[];splits=[];selected=[];scale_audit=[]
    y=d.target_mci.to_numpy()
    for fold in sorted(d.outer_fold.unique()):
        start=time.monotonic()
        tr=np.flatnonzero(d.outer_fold.ne(fold));te=np.flatnonzero(d.outer_fold.eq(fold))
        assert set(d.iloc[tr].RID).isdisjoint(d.iloc[te].RID)
        inner=list(StratifiedKFold(3,shuffle=True,random_state=SEED+int(fold)).split(tr,y[tr]))
        prepared=[]
        for j,(it,iv) in enumerate(inner,1):
            ii,jj=tr[it],tr[iv]
            assert set(ii).isdisjoint(te) and set(jj).isdisjoint(te)
            prep=fit_preprocessor(d.iloc[ii])
            assert set(prep['fit_RIDs']).isdisjoint(d.iloc[jj].RID) and set(prep['fit_RIDs']).isdisjoint(d.iloc[te].RID)
            prepared.append((j,transform(d.iloc[ii],prep),y[ii],transform(d.iloc[jj],prep),y[jj]))
            scale_audit.append({'outer_fold':int(fold),'inner_fold':j,**prep})
            for role,ids in [('train',ii),('validation',jj)]:
                splits.extend({'outer_fold':int(fold),'inner_fold':j,'role':role,'RID':int(d.iloc[i].RID)} for i in ids)
        candidates=[]
        for ci,(lr,wd) in enumerate(CONFIGS):
            aucs=[];best_epochs=[]
            for j,x,yy,xv,yv in prepared:
                model,h,best_epoch=train_model(x,yy,lr,wd,SEED+100*int(fold)+j,validation=(xv,yv))
                auc=roc_auc_score(yv,predict(model,xv));aucs.append(auc);best_epochs.append(best_epoch)
                tuning.append({'outer_fold':int(fold),'config_id':ci,'learning_rate':lr,'weight_decay':wd,
                               'inner_fold':j,'best_epoch':best_epoch,'stopped_epoch':len(h),'validation_auc':auc})
                histories.extend({'outer_fold':int(fold),'config_id':ci,'inner_fold':j,'stage':'inner',**row} for row in h)
            candidates.append({'config_id':ci,'learning_rate':lr,'weight_decay':wd,
                               'inner_mean_auc':float(np.mean(aucs)),'refit_epochs':int(np.median(best_epochs))})
        # Prespecified tie rule: stronger decay, then lower learning rate.
        choice=sorted(candidates,key=lambda a:(-a['inner_mean_auc'],-a['weight_decay'],a['learning_rate']))[0]
        selected.append({'outer_fold':int(fold),**choice})
        prep=fit_preprocessor(d.iloc[tr]);xt=transform(d.iloc[tr],prep);xe=transform(d.iloc[te],prep)
        scale_audit.append({'outer_fold':int(fold),'inner_fold':0,**prep})
        for seed in seeds:
            model,h,_=train_model(xt,y[tr],choice['learning_rate'],choice['weight_decay'],
                                  seed+1000*int(fold),epochs=choice['refit_epochs'])
            p=predict(model,xe);probs[seed][te]=p
            prefix=out/'restricted'/f'M4_seed_{seed}_fold_{fold}'
            torch.save(model.state_dict(),prefix.with_suffix('.pt'))
            write_json({'preprocessor':prep,'training_seed':seed+1000*int(fold),
                        'seed_series':seed,'outer_fold':int(fold),'selection':choice,
                        'training_RIDs':d.iloc[tr].RID.astype(int).tolist(),
                        'test_RIDs':d.iloc[te].RID.astype(int).tolist()},prefix.with_suffix('.json'))
            restored=BloodMLP();restored.load_state_dict(torch.load(prefix.with_suffix('.pt'),weights_only=True))
            np.testing.assert_array_equal(predict(restored,xe),p)
            train_metrics=metrics(y[tr],predict(model,xt))
            fold_rows.append({'model':'M4','seed':seed,'fold':int(fold),'train_n':len(tr),'test_n':len(te),
                              **choice,'train_auc_apparent':train_metrics['roc_auc'],**metrics(y[te],p)})
            histories.extend({'outer_fold':int(fold),'seed':seed,'stage':'outer_refit',**row} for row in h)
        print(f'{out.parent.name}/{out.name}: outer fold {fold}/5 completed in {time.monotonic()-start:.1f}s; epochs={choice["refit_epochs"]}',flush=True)
        save(pd.DataFrame(fold_rows),out/'M4_fold_metrics.csv')
        save(pd.DataFrame(tuning),out/'inner_cv_tuning.csv')
        save(pd.DataFrame(selected),out/'selected_configs.csv')
    for p in probs.values():
        assert np.isfinite(p).all() and ((p>0)&(p<1)).all()
    save(pd.DataFrame(histories),out/'training_history.csv')
    save(pd.DataFrame(splits),out/'restricted/inner_split_manifest.csv')
    write_json(scale_audit,out/'restricted/preprocessing_audit.json')
    return probs


def compare(d,predictions,out,repetitions=2000):
    y=d.target_mci.to_numpy();names=list(predictions)
    metric_rows=[{'model':n,**metrics(y,predictions[n])} for n in names]
    rng=np.random.default_rng(SEED+1000)
    ids=[np.flatnonzero(y==v) for v in [0,1]]
    boot=np.empty((repetitions,len(names),3))
    for rep in range(repetitions):
        ii=np.concatenate([rng.choice(g,len(g),replace=True) for g in ids]);yy=y[ii]
        for k,n in enumerate(names):
            p=predictions[n][ii];z=p>=.5
            boot[rep,k]=[roc_auc_score(yy,p),.5*(z[yy==1].mean()+(~z[yy==0]).mean()),np.mean((p-yy)**2)]
    for k,row in enumerate(metric_rows):
        for j,name in enumerate(['roc_auc','balanced_accuracy','brier_score']):
            row[name+'_ci_low'],row[name+'_ci_high']=np.quantile(boot[:,k,j],[.025,.975])
    save(pd.DataFrame(metric_rows),out/'model_metrics.csv')
    paired=[]
    for a,b in [('M1','M0'),('M4','M1'),('M4','M0')]:
        ia,ib=names.index(a),names.index(b)
        for j,name in enumerate(['roc_auc','balanced_accuracy','brier_score']):
            lo,hi=np.quantile(boot[:,ia,j]-boot[:,ib,j],[.025,.975])
            paired.append({'comparison':a+' minus '+b,'metric':name,
                           'difference':metric_rows[ia][name]-metric_rows[ib][name],
                           'conditional_ci_low':lo,'conditional_ci_high':hi})
    save(pd.DataFrame(paired),out/'paired_comparisons.csv')
    frame=d[['RID','target_mci','outer_fold']].copy()
    for n,p in predictions.items():frame['p_'+n]=p
    save(frame,out/'restricted/oof_predictions.csv')
    return metric_rows


def run_analysis(d,out,seeds):
    out.mkdir(parents=True,exist_ok=True);(out/'restricted').mkdir(exist_ok=True)
    save(d,out/'restricted/input_snapshot.csv')
    p0,_,_=fit_cv(d,'M0',out/'M0')
    p1,_,_=fit_cv(d,'M1',out/'M1')
    p4=fit_m4(d,out/'M4',seeds)
    keys=['outer_fold','inner_fold','role','RID']
    manifests=[pd.read_csv(out/m/'restricted/inner_split_manifest.csv').sort_values(keys).reset_index(drop=True) for m in ['M0','M1','M4']]
    assert manifests[0].equals(manifests[1]) and manifests[0].equals(manifests[2])
    rows=compare(d,{'M0':p0,'M1':p1,'M4':p4[SEED]},out)
    seed_rows=[{'seed':s,**metrics(d.target_mci,p)} for s,p in p4.items()]
    save(pd.DataFrame(seed_rows),out/'M4_seed_metrics.csv')
    frame=d[['RID','target_mci','outer_fold']].copy()
    for s,p in p4.items():frame[f'p_M4_seed_{s}']=p
    save(frame,out/'restricted/M4_all_seed_predictions.csv')
    print(json.dumps({'analysis':out.name,'n':len(d),'metrics':rows},ensure_ascii=False),flush=True)
    return rows


def main(args):
    out=args.output
    if (out/'run_complete.json').exists():raise RuntimeError('Completed run exists; choose a new output directory.')
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    project=args.project
    source=project/'restricted/model_matrix_293.csv'
    d=pd.read_csv(source).sort_values('RID').reset_index(drop=True)
    manifest=pd.read_csv(project/'restricted/fixed_outer_folds.csv').sort_values('RID').reset_index(drop=True)
    prov=pd.read_csv(project/'restricted/cohort_293_with_provenance.csv').sort_values('RID').reset_index(drop=True)
    assert d[['RID','target_mci','outer_fold']].equals(manifest)
    assert len(d)==293 and d.RID.is_unique and d.target_mci.value_counts().to_dict()=={0:190,1:103}
    assert d.RID.equals(prov.RID) and prov.blood_phase.eq('ADNI4').all()
    assert np.isfinite(d[DEMO+BLOOD]).all().all() and d[BLOOD].gt(0).all().all()
    np.testing.assert_allclose(d[DEMO+BLOOD],prov[DEMO+BLOOD])
    raw=Path('database')
    rawblood=pd.read_csv(next(raw.glob('UPENN_PLASMA_FUJIREBIO*.csv')))
    rr=rawblood.iloc[(prov.blood_source_row-2).astype(int)].reset_index(drop=True)
    assert rr.RID.equals(d.RID);np.testing.assert_allclose(rr[BLOOD],d[BLOOD])
    config={'status':'specified_before_fit','date':'2026-11-06','parameters':321,
        'blood_encoder':'Linear(4,16),ReLU,Dropout(0.1),Linear(16,8),ReLU',
        'classifier':'Concat blood embedding + age/sex/education; Linear(11,8),ReLU,Dropout(0.1),Linear(8,1)',
        'features':BLOOD+DEMO,'excluded':'All PET, identifiers, visit codes, QC, batch, and diagnosis-derived predictors',
        'loss':'Unweighted BCEWithLogitsLoss','optimizer':'AdamW','batch_size':32,
        'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'min_delta':MIN_DELTA,
        'config_grid':[{'lr':lr,'weight_decay':wd} for lr,wd in CONFIGS],
        'selection':'Mean inner validation AUC of checkpoints selected by minimum inner validation BCE; ties prefer stronger weight decay then lower learning rate',
        'outer_refit_epochs':'Median of three selected-configuration inner best epochs; no outer test used for stopping',
        'outer_folds':'Previously fixed patient-stratified five folds','inner_folds':'3, random_state=20261106 + outer fold; shared with M0/M1',
        'seed_series':REPEAT_SEEDS,'seed_implementation':'Inner:20261106 + 100*outer + inner. Outer:seed_series + 1000*outer.',
        'seed_repeats':'Same inner-selected settings and epoch counts; varying outer initialization, shuffling, dropout only. No best-seed selection.',
        'primary_result':'M4 seed series 20261106','classification_threshold':.5,
        'bootstrap':'2000 paired patient resamples stratified by true class, seed20262106, conditional on fixed OOF predictions; not full retraining uncertainty',
        'sensitivities':['180d','exclude_batch3','both_diagnoses_90d'],
        'sensitivity_policy':'Refit all three models, retaining original outer fold IDs; retune within each subset; primary seed only',
        'device':'CPU single thread; deterministic algorithms',
        'source_sha256':{'data':sha(source),'folds':sha(project/'restricted/fixed_outer_folds.csv'),
                         'provenance':sha(project/'restricted/cohort_293_with_provenance.csv'),
                         'script':sha(Path(__file__)),'baseline_code':sha(Path(__file__).with_name('run_m1.py'))}}
    write_json(config,out/'run_config.json')
    smoke=smoke_check(d);write_json(smoke,out/'smoke_checks.json')
    print('Input, determinism and independent forward checks passed. Starting nested training.',flush=True)
    primary=run_analysis(d,out,REPEAT_SEEDS)
    # Refit, then compare against prior saved results without using them in selection.
    oof=pd.read_csv(out/'restricted/oof_predictions.csv')
    old0=Path('outputs/M0_Demographics_v01/restricted/M0_oof_predictions.csv')
    old1=Path('outputs/M1_Blood_v01/restricted/paired_oof_predictions.csv')
    baseline_checks={}
    for name,path,col in [('M0',old0,'p_MCI_M0'),('M1',old1,'p_MCI_M1')]:
        if path.exists():
            previous=pd.read_csv(path).sort_values('RID').reset_index(drop=True)
            assert previous[['RID','target_mci','outer_fold']].equals(oof[['RID','target_mci','outer_fold']])
            diff=float(np.max(np.abs(previous[col]-oof['p_'+name])))
            assert diff<1e-10
            baseline_checks[name+'_previous_prediction_max_abs_difference']=diff
    sens=[]
    for name,mask,expected in [('180d',prov.blood_pet_gap_days.le(180),292),
                              ('exclude_batch3',~prov.batch3_comment,212),
                              ('both_diagnoses_90d',prov.both_diagnoses_concordant_90d,285)]:
        sub=d[mask].reset_index(drop=True);assert len(sub)==expected
        print('Starting sensitivity '+name,flush=True)
        rows=run_analysis(sub,out/'sensitivity'/name,[SEED])
        sens.extend({'analysis':name,'n':len(sub),'CN':int(sub.target_mci.eq(0).sum()),
                     'MCI':int(sub.target_mci.eq(1).sum()),**row} for row in rows)
    save(pd.DataFrame(sens),out/'sensitivity_summary.csv')
    versions={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
              'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'joblib':joblib.__version__}
    import matplotlib,scipy
    versions.update(matplotlib=matplotlib.__version__,scipy=scipy.__version__)
    write_json(versions,out/'runtime_versions.json')
    (out/'requirements.txt').write_text('\n'.join(k+'=='+v for k,v in versions.items() if k!='python')+'\n')
    for file in ['run_m4.py','run_m1.py']:shutil.copy2(Path(__file__).with_name(file),out/file)
    checks={'source_values_match_raw_blood':True,'same_patients_labels_and_folds':True,
            'all_models_same_inner_partitions':True,'no_outer_test_early_stopping':True,
            'train_only_scalers':True,'all_checkpoints_reload_exactly':True,
            'all_models_refit_in_each_sensitivity':True,**smoke,**baseline_checks}
    write_json(checks,out/'validation_checks.json')
    write_json({'status':'completed','primary':primary,'validation':checks},out/'run_complete.json')
    print('All primary fits, seed repeats, and three sensitivity analyses completed.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,default=Path('outputs/FBP_ADNI4_Project_v01'))
    p.add_argument('--output',type=Path,default=Path('outputs/M4_Blood_MLP_v01'))
    main(p.parse_args())
