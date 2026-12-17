"""ADNI4 CN/MCI exploratory audit. No patient-level exports.
Run from the repository root after the regional PET analysis.
Tested on numpy 2.3.3, pandas 2.3.2, scipy 1.16.2, scikit-learn 1.7.2.
The output CSV is written under outputs/. Add --images to check ZIPs.
Each row is one pooled out-of-fold estimate on the same 293 people.
k=0 uses the saved folds. k=1..10 uses new stratified splits. k=11..15
holds out PET sites in outer folds. Inner folds always stratify by label.
base uses the original C grid, expanded adds 0.001 and 0.01, fixed uses C=1.
fine and plusInt always use the expanded grid except under fixed.
All models include age, sex, education. T = p-tau217 alone. noT = the other
three markers. G = global SUVR. M1 = all four blood markers, M3 = M1+G,
M3R = M1+4 regional SUVR, fine = M1+20 cortical ROI, plusInt = M3R+16
standardized blood x regional PET products. br_ = Brier score, others AUC.
Repeated splits are correlated and do not constitute external validation.
"""
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--images', action='store_true', help='Verify original image ZIP archives')
args = parser.parse_args()
destination = Path('outputs/ADNI4_stability.csv')

def verify_images():
    import glob, zipfile, collections, csv, re
    co = list(csv.DictReader(open(glob.glob('outputs/FBP*/restricted/cohort_293*')[0], encoding='utf-8-sig')))
    keys = {(x['PTID'], x['pet_date'], x['LONIUID']) for x in co}
    totals = collections.Counter()
    kinds = collections.Counter()
    for name in glob.glob('database/*.zip'):
        with zipfile.ZipFile(name) as z:
            for info in z.infolist():
                _, pt, tr, d, i, f = info.filename.split('/')
                key = (pt, d[:10], i.lstrip('I'))
                if key in keys and tr.startswith('AV45_'):
                    data = z.read(info)
                    totals[key] += 1
                    kinds[data[128:132] == b'DICM'] += 1
    print(len(keys), len(totals), collections.Counter(totals.values()), kinds)
    assert len(keys) == len(totals) == 293 and set(totals.values()) == {96} and (kinds[True] == 28128)
if args.images:
    verify_images()
import glob, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata

def read(p):
    return pd.read_csv(glob.glob('outputs/' + p)[0])
d = read('Reg*/restricted/regional_model_matrix*')
raw = read('Reg*/restricted/raw_roi_snapshot*')
d = d.merge(read('FBP*/restricted/cohort_293*')[['RID', 'pet_site']], on='RID', validate='1:1')
r = d[['RID', 'LONIUID']].merge(raw, how='left', on=['RID', 'LONIUID'], validate='1:1').filter(regex='^CTX_.*_SUVR$').to_numpy()
print('roi', r.shape, np.isnan(r).sum())
y = d.target_mci.to_numpy()
B = np.log2(d[['pT217_F', 'AB42_AB40_F', 'NfL_F', 'GFAP_F']].to_numpy())
G = d[['SUMMARY_SUVR']].to_numpy()
R = d.filter(regex='^PET_').to_numpy()
D = d[['age_at_blood_years_approx', 'education_years', 'sex_female']].to_numpy()
print('pc1', np.linalg.eigvalsh(np.corrcoef(R.T))[-1] / 4)

def auc(y, p):
    n = y.sum()
    return (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))

def run(k, mode):

    def split(cv):
        return [(np.where(cv != f)[0], np.where(cv == f)[0]) for f in range(1, 6)]
    if k == 0:
        folds = split(d.outer_fold.to_numpy())
    elif k < 11:
        folds = StratifiedKFold(5, shuffle=True, random_state=42 + k).split(D, y)
    else:
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=42 + k).split(D, y, d.pet_site)
    results = {}
    for f, (tr, te) in enumerate(folds, 1):
        inn = [(tr[a], tr[b]) for a, b in StratifiedKFold(3, shuffle=True, random_state=20261106 + f + k * 100).split(D[tr], y[tr])]

        def build(a):

            def z(X):
                return (X - X[a].mean(0)) / X[a].std(0)
            b, g, u = (z(B), z(G), z(R))
            h = np.c_[z(D[:, :2]), D[:, 2]]
            return {
                'M1': np.c_[h, b],
                'M3': np.c_[h, g, b],
                'M3R': np.c_[h, u, b],
                'noT': np.c_[h, b[:, 1:]],
                'noT+G': np.c_[h, g, b[:, 1:]],
                'T': np.c_[h, b[:, 0]],
                'plusInt': np.c_[h, u, b, z((u[:, :, None] * b[:, None, :]).reshape(len(y), -1))],
                'fine': np.c_[h, z(r), b]}
        sets = [] if mode == 'fixed' else [(a, v, build(a)) for a, v in inn]
        for m, X in build(tr).items():

            def pred(X, a, v, C):
                return LogisticRegression(C=C, max_iter=2000, tol=1e-08, solver='lbfgs').fit(X[a], y[a]).predict_proba(X[v])[:, 1]
            cs = [0.1, 1.0, 10.0] if m not in ['fine', 'plusInt'] else [0.001, 0.01, 0.1, 1.0, 10.0]
            if mode == 'expanded':
                cs = [0.001, 0.01, 0.1, 1.0, 10.0]
            if mode == 'fixed':
                cs = [1.0]
            c = 1.0 if mode == 'fixed' else max(cs, key=lambda c: np.mean([auc(y[v], pred(mat[m], a, v, c)) for a, v, mat in sets]))
            results.setdefault(m, np.zeros(len(y)))[te] = pred(X, tr, te, c)
    if k == 0 and mode == 'base':
        ref = read('Reg*/restricted/paired_oof*').set_index('RID').loc[d.RID]
        for m in ['M1', 'M3', 'M3R']:
            print(m, 'max diff', np.max(abs(results[m] - ref['p_MCI_' + m])))
    out = {m: auc(y, p) for m, p in results.items()}
    out.update({'br_' + m: np.mean((p - y) ** 2) for m, p in results.items()})
    out.update(mode=mode, k=k, split='original' if k == 0 else 'stratified' if k <= 10 else 'site')
    return out
assert len(d) == 293 and d.RID.is_unique and (y.sum() == 103) and (r.shape == (293, 20))
allres = pd.DataFrame([run(k, mode) for mode in ('base', 'expanded', 'fixed') for k in range(16)])
allres.to_csv(destination, index=False)
for key, s in allres.groupby(['mode', 'split']):
    print(key)
    for a, b in [('M3R', 'M1'), ('M3', 'M1'), ('noT+G', 'noT'), ('plusInt', 'M3R'), ('fine', 'M1'), ('M1', 'T')]:
        diff = s[a] - s[b]
        print(a, b, np.round([diff.mean(), diff.min(), diff.max(), (diff > 0).sum(), (s['br_' + a] - s['br_' + b]).mean()], 5))
