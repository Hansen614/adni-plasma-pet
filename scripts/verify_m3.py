"""Independent array-based primary M3 refit, without Pipeline/GridSearchCV."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

out=Path('outputs/M3_Fusion_v01')
d=pd.read_csv(out/'restricted/input_snapshot.csv')
p=pd.read_csv(out/'restricted/paired_oof_predictions.csv')
folds=pd.read_csv(out/'M3_fold_metrics.csv').set_index('fold')
assert d[['RID','target_mci','outer_fold']].equals(p[['RID','target_mci','outer_fold']])
columns=['age_at_blood_years_approx','education_years','sex_female','pT217_F','AB42_AB40_F','NfL_F','GFAP_F','SUMMARY_SUVR']
x=d[columns].to_numpy(float);x[:,3:7]=np.log2(x[:,3:7]);y=d.target_mci.to_numpy()
continuous=[0,1,3,4,5,6,7]
def transform(train,test):
    mean=train[:,continuous].mean(axis=0);sd=train[:,continuous].std(axis=0)
    sd[sd==0]=1
    a=train.copy();b=test.copy()
    a[:,continuous]=(a[:,continuous]-mean)/sd
    b[:,continuous]=(b[:,continuous]-mean)/sd
    return a,b
def estimator(c):return LogisticRegression(C=c,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=20261106)
q=np.full(len(d),np.nan)
for f in range(1,6):
    tr=np.flatnonzero(d.outer_fold.ne(f));te=np.flatnonzero(d.outer_fold.eq(f))
    splits=list(StratifiedKFold(3,shuffle=True,random_state=20261106+f).split(x[tr],y[tr]))
    scores=[]
    for c in [.1,1.,10.]:
        aucs=[]
        for it,iv in splits:
            a,b=transform(x[tr[it]],x[tr[iv]])
            model=estimator(c).fit(a,y[tr[it]])
            aucs.append(roc_auc_score(y[tr[iv]],model.predict_proba(b)[:,1]))
        scores.append(np.mean(aucs))
    chosen=[.1,1.,10.][int(np.argmax(scores))]
    assert chosen==folds.loc[f,'selected_C']
    a,b=transform(x[tr],x[te]);model=estimator(chosen).fit(a,y[tr])
    q[te]=model.predict_proba(b)[:,1]
np.testing.assert_allclose(q,p.p_MCI_M3,rtol=0,atol=1e-8)
r=json.loads((out/'M3_results.json').read_text())
np.testing.assert_allclose(roc_auc_score(y,q),r['primary']['metrics']['M3']['roc_auc'])
assert confusion_matrix(y,q>=.5).tolist()==r['primary']['confusion_matrices']['M3']
checks={'manual_array_standardization_and_nested_tuning_match':True,'all_five_selected_C_match':True,
        'all_293_probabilities_match_within_1e_minus8':True,
        'max_absolute_probability_difference':float(np.abs(q-p.p_MCI_M3).max()),
        'AUC_and_confusion_matrix_reproduced':True}
(out/'independent_verification.json').write_text(json.dumps(checks,indent=2))
shutil.copy2(__file__,out/'verify_m3.py')
print(json.dumps(checks))
