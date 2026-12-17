"""Independent raw-array nested-CV verification of both regional primary models."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

out=Path('outputs/Regional_PET_LR_v01')
d=pd.read_csv(out/'restricted/regional_model_matrix_293.csv').sort_values('RID').reset_index(drop=True)
p=pd.read_csv(out/'restricted/paired_oof_predictions.csv')
assert d[['RID','target_mci','outer_fold']].equals(p[['RID','target_mci','outer_fold']])
summary=json.loads((out/'comparison_results.json').read_text())
regional=['PET_FRONTAL_SUVR','PET_CINGULATE_SUVR','PET_PARIETAL_SUVR','PET_TEMPORAL_SUVR']
blood=['pT217_F','AB42_AB40_F','NfL_F','GFAP_F']
checks={}
for name in ['M2R','M3R']:
    cols=['age_at_blood_years_approx','education_years']+regional+['sex_female']+(blood if name=='M3R' else [])
    x=d[cols].to_numpy(float);y=d.target_mci.to_numpy()
    if name=='M3R':x[:,7:]=np.log2(x[:,7:])
    continuous=[i for i in range(x.shape[1]) if i!=6]
    folds=pd.read_csv(out/name/'fold_metrics.csv').set_index('fold')
    def transform(a,b):
        mean=a[:,continuous].mean(axis=0);sd=a[:,continuous].std(axis=0);sd[sd==0]=1
        aa=a.copy();bb=b.copy();aa[:,continuous]=(aa[:,continuous]-mean)/sd;bb[:,continuous]=(bb[:,continuous]-mean)/sd
        return aa,bb
    def model(c):return LogisticRegression(C=c,solver='lbfgs',max_iter=2000,tol=1e-8,class_weight=None,random_state=20261106)
    q=np.full(len(d),np.nan)
    for f in range(1,6):
        tr=np.flatnonzero(d.outer_fold.ne(f));te=np.flatnonzero(d.outer_fold.eq(f))
        inner=list(StratifiedKFold(3,shuffle=True,random_state=20261106+f).split(x[tr],y[tr]))
        scores=[]
        for c in [.1,1.,10.]:
            aucs=[]
            for it,iv in inner:
                a,b=transform(x[tr[it]],x[tr[iv]])
                fitted=model(c).fit(a,y[tr[it]])
                aucs.append(roc_auc_score(y[tr[iv]],fitted.predict_proba(b)[:,1]))
            scores.append(np.mean(aucs))
        selected=[.1,1.,10.][int(np.argmax(scores))]
        assert selected==folds.loc[f,'selected_C']
        a,b=transform(x[tr],x[te]);fitted=model(selected).fit(a,y[tr]);q[te]=fitted.predict_proba(b)[:,1]
    np.testing.assert_allclose(q,p['p_MCI_'+name],atol=1e-8,rtol=0)
    np.testing.assert_allclose(roc_auc_score(y,q),summary['metrics'][name]['roc_auc'])
    assert confusion_matrix(y,q>=.5).tolist()==summary['confusion_matrices'][name]
    checks[name]={'independent_array_based_inner_tuning_and_preprocessing_match':True,
                  'all_selected_C_match':True,'all_probabilities_match_within_1e_minus8':True,
                  'max_absolute_prediction_error':float(np.abs(q-p['p_MCI_'+name]).max()),
                  'AUC_and_confusion_matrix_match':True}
(out/'independent_verification.json').write_text(json.dumps(checks,indent=2))
shutil.copy2(__file__,out/'verify_regional_pet.py')
print(json.dumps(checks))
