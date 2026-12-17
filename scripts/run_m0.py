"""M0 demographics baseline: fixed outer folds, nested tuning, patient-level OOF evaluation."""
import argparse
import hashlib
import json
import platform
import shutil
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['age_at_blood_years_approx', 'sex_female', 'education_years']
CONTINUOUS = ['age_at_blood_years_approx', 'education_years']
SEED = 20261106


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def scores(y, p):
    pred = np.asarray(p) >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'roc_auc': roc_auc_score(y, p), 'accuracy': accuracy_score(y, pred),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'sensitivity_MCI': tp/(tp+fn), 'specificity_CN': tn/(tn+fp),
            'f1_MCI': f1_score(y, pred, zero_division=0),
            'average_precision': average_precision_score(y, p),
            'brier_score': brier_score_loss(y, p), 'log_loss': log_loss(y, p, labels=[0,1])}


def main(args):
    out = args.output
    private = out/'restricted'
    private.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data).sort_values('RID').reset_index(drop=True)
    declared_folds = pd.read_csv(args.folds).sort_values('RID').reset_index(drop=True)
    plan = json.loads(args.plan.read_text())
    assert plan['models']['M0_demographics'] == FEATURES
    assert data[['RID','target_mci','outer_fold']].equals(declared_folds[['RID','target_mci','outer_fold']])
    assert data.RID.is_unique and len(data) == 293
    assert data.target_mci.value_counts().to_dict() == {0:190, 1:103}
    assert set(data.outer_fold) == {1,2,3,4,5}
    assert data[FEATURES].notna().all().all()
    assert np.isfinite(data[FEATURES].to_numpy()).all()
    assert data.sex_female.isin([0,1]).all()
    assert data.age_at_blood_years_approx.between(40,110).all()
    assert data.education_years.between(0,20).all()
    save(data[['RID','target_mci','outer_fold']+FEATURES],private/'M0_input_snapshot.csv')
    config = {'model':'M0_demographics','status':'planned_before_fit','date':'2026-11-06',
              'features':FEATURES,'target':{'CN':0,'MCI':1},'class_weight':None,
              'outer_folds':'pre-existing fixed five patient-stratified folds',
              'inner_folds':3,'C_grid':[0.1,1.0,10.0],'selection_metric':'roc_auc',
              'tie_break':'First C in ascending grid, i.e. strongest regularization',
              'preprocessing':'Age and education standardized inside every training fold; sex stays binary; no imputation',
              'threshold':0.5,'seed':SEED,'bootstrap_replicates':args.bootstrap,
              'bootstrap':'Patient-level stratified resampling of fixed OOF predictions; conditional intervals, not full retraining uncertainty',
              'source_hashes':{'data':sha(args.data),'folds':sha(args.folds),'plan':sha(args.plan)}}
    (out/'run_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    X, y = data[FEATURES], data.target_mci.to_numpy()
    p = np.full(len(data),np.nan)
    prior = np.full(len(data),np.nan)
    coverage = np.zeros(len(data),dtype=int)
    fold_stats, tuning, coefficients, split_manifest, scaler_audit = [], [], [], [], []
    for fold in sorted(data.outer_fold.unique()):
        train_idx = np.flatnonzero(data.outer_fold.ne(fold))
        test_idx = np.flatnonzero(data.outer_fold.eq(fold))
        assert not set(data.iloc[train_idx].RID) & set(data.iloc[test_idx].RID)
        inner = list(StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+int(fold))
                     .split(X.iloc[train_idx],y[train_idx]))
        for inner_fold,(it,iv) in enumerate(inner,1):
            assert set(train_idx[it]).isdisjoint(set(test_idx))
            assert set(train_idx[iv]).isdisjoint(set(test_idx))
            for role,positions in [('train',train_idx[it]),('validation',train_idx[iv])]:
                split_manifest.extend({'outer_fold':int(fold),'inner_fold':inner_fold,'role':role,
                                       'RID':int(data.iloc[i].RID)} for i in positions)
        prep = ColumnTransformer([('continuous',StandardScaler(),CONTINUOUS),
                                  ('sex','passthrough',['sex_female'])],remainder='drop')
        pipe = Pipeline([('preprocess',prep),('classifier',LogisticRegression(
            C=1.,solver='lbfgs',max_iter=2000,tol=1e-8,class_weight=None,random_state=SEED))])
        search = GridSearchCV(pipe,{'classifier__C':[.1,1.,10.]},scoring='roc_auc',cv=inner,
                              refit=True,n_jobs=1,error_score='raise',return_train_score=False)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            search.fit(X.iloc[train_idx],y[train_idx])
        model = search.best_estimator_
        p[test_idx] = model.predict_proba(X.iloc[test_idx])[:,1]
        prior[test_idx] = y[train_idx].mean()
        coverage[test_idx] += 1
        scaler = model.named_steps['preprocess'].named_transformers_['continuous']
        np.testing.assert_allclose(scaler.mean_,X.iloc[train_idx][CONTINUOUS].mean())
        np.testing.assert_allclose(scaler.var_,X.iloc[train_idx][CONTINUOUS].var(ddof=0))
        for j,feature in enumerate(CONTINUOUS):
            scaler_audit.append({'outer_fold':int(fold),'feature':feature,'train_mean':scaler.mean_[j],
                                 'train_scale':scaler.scale_[j],'training_rows':len(train_idx)})
        classifier = model.named_steps['classifier']
        assert classifier.n_features_in_ == 3 and classifier.n_iter_.max() < 2000
        transformed = model.named_steps['preprocess'].transform(X.iloc[test_idx])
        manual = 1/(1+np.exp(-(transformed @ classifier.coef_[0]+classifier.intercept_[0])))
        np.testing.assert_allclose(manual,p[test_idx],atol=1e-12)
        model_path=private/f'M0_fold_{fold}.joblib'
        joblib.dump(model,model_path)
        np.testing.assert_allclose(joblib.load(model_path).predict_proba(X.iloc[test_idx])[:,1],p[test_idx])
        fold_stats.append({'fold':int(fold),'train_n':len(train_idx),'test_n':len(test_idx),
                           'test_CN':int(sum(y[test_idx]==0)),'test_MCI':int(sum(y[test_idx]==1)),
                           'selected_C':search.best_params_['classifier__C'],
                           'selected_inner_mean_auc':search.best_score_,**scores(y[test_idx],p[test_idx])})
        result=pd.DataFrame(search.cv_results_)
        for _,row in result.iterrows():
            tuning.append({'outer_fold':int(fold),'C':row['param_classifier__C'],
                           'inner_mean_auc':row.mean_test_score,'inner_sd_auc':row.std_test_score,
                           'inner_rank':row.rank_test_score})
        for name,coef in zip(CONTINUOUS+['sex_female'],classifier.coef_[0]):
            coefficients.append({'fold':int(fold),'feature':name,'coefficient':float(coef),
                                 'odds_ratio':float(np.exp(coef)),
                                 'unit':'1 training SD' if name in CONTINUOUS else 'female vs male',
                                 'note':'Regularized fold estimates; descriptive, not causal or inferential'})
    assert np.isfinite(p).all() and (coverage==1).all() and ((p>0)&(p<1)).all()
    # Independent pairwise AUC and manual confusion-count checks.
    pos,neg=p[y==1],p[y==0]
    manual_auc=((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))
    assert np.isclose(manual_auc,roc_auc_score(y,p))
    pred=(p>=.5).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1])
    assert cm.sum()==len(y)
    assert cm[1,1] == np.sum((y==1)&(p>=.5))
    overall=scores(y,p)
    rng=np.random.default_rng(SEED+1000)
    boot=[]
    class_indices=[np.flatnonzero(y==k) for k in [0,1]]
    for _ in range(args.bootstrap):
        idx=np.concatenate([rng.choice(i,size=len(i),replace=True) for i in class_indices])
        boot.append(scores(y[idx],p[idx]))
    boot=pd.DataFrame(boot)
    metric_table=pd.DataFrame([{'metric':k,'estimate':v,'conditional_ci_low':boot[k].quantile(.025),
                               'conditional_ci_high':boot[k].quantile(.975)} for k,v in overall.items()])
    save(metric_table,out/'M0_metrics.csv')
    save(pd.DataFrame(fold_stats),out/'M0_fold_metrics.csv')
    save(pd.DataFrame(tuning),out/'inner_cv_tuning.csv')
    save(pd.DataFrame(coefficients),out/'coefficients_by_fold.csv')
    save(pd.DataFrame(scaler_audit),out/'scaler_audit.csv')
    save(pd.DataFrame(split_manifest),private/'inner_split_manifest.csv')
    oof=data[['RID','target_mci','outer_fold']].copy()
    oof['p_MCI_M0']=p;oof['prediction_at_0_5']=pred;oof['training_prevalence_only_probability']=prior
    save(oof,private/'M0_oof_predictions.csv')
    save(pd.DataFrame(cm,index=['actual_CN','actual_MCI']).rename(columns={0:'predicted_CN',1:'predicted_MCI'}).reset_index(names='actual'),out/'confusion_matrix.csv')
    descriptions=[]
    for label in [0,1]:
        group=data[data.target_mci.eq(label)]
        descriptions.append({'group':'CN' if label==0 else 'MCI','n':len(group),
          'age_mean':group.age_at_blood_years_approx.mean(),'age_sd':group.age_at_blood_years_approx.std(),
          'female_n':int(group.sex_female.sum()),'female_percent':100*group.sex_female.mean(),
          'education_mean':group.education_years.mean(),'education_sd':group.education_years.std()})
    save(pd.DataFrame(descriptions),out/'M0_demographics_table.csv')
    dummy={'accuracy':float(np.mean(y==0)),'balanced_accuracy':.5,'sensitivity_MCI':0.,'specificity_CN':1.}
    comparison=pd.DataFrame([{'model':'Always CN (classification rule)',**dummy},
                            {'model':'M0 demographics (OOF)',**overall}])
    save(comparison,out/'baseline_comparison.csv')
    quantiles=pd.qcut(pd.Series(p),q=5,duplicates='drop')
    calibration=pd.DataFrame({'bin':quantiles,'probability':p,'target':y}).groupby('bin',observed=True).agg(
        n=('target','size'),mean_predicted=('probability','mean'),observed_MCI_fraction=('target','mean')).reset_index()
    save(calibration,out/'calibration_bins.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(11,8.4),layout='constrained')
    fpr,tpr,_=roc_curve(y,p)
    axs[0,0].plot(fpr,tpr,color='#267e98',lw=2,label=f'Pooled OOF AUC = {overall["roc_auc"]:.3f}')
    axs[0,0].plot([0,1],[0,1],'--',color='#888',label='Chance reference')
    axs[0,0].set(xlabel='False positive rate',ylabel='True positive rate (MCI)',title='A. ROC: held-out predictions')
    axs[0,0].legend(loc='lower right',fontsize=9)
    axs[0,1].imshow(cm,cmap='Blues',vmin=0)
    for i in range(2):
        for j in range(2):
            axs[0,1].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=23,color='white' if cm[i,j]>cm.max()/2 else '#243540')
    axs[0,1].set(xticks=[0,1],xticklabels=['CN','MCI'],yticks=[0,1],yticklabels=['CN','MCI'],
                 xlabel='Predicted',ylabel='Actual',title='B. Confusion matrix: threshold = 0.5')
    axs[1,0].plot([0,1],[0,1],'--',color='#888',label='Ideal calibration')
    axs[1,0].plot(calibration.mean_predicted,calibration.observed_MCI_fraction,'o-',color='#267e98',label='5 quantile bins')
    axs[1,0].set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted MCI probability',ylabel='Observed MCI fraction',title='C. Calibration (descriptive)')
    axs[1,0].legend(fontsize=9)
    for label,color,name in [(0,'#267e98','CN'),(1,'#df9d3b','MCI')]:
        axs[1,1].hist(p[y==label],bins=np.linspace(0,1,16),alpha=.65,color=color,label=name)
    axs[1,1].axvline(.5,color='#555',ls='--',label='Fixed 0.5 threshold')
    axs[1,1].set(xlabel='Predicted MCI probability',ylabel='Participants',title='D. Overlap of predicted probabilities')
    axs[1,1].legend(fontsize=9)
    fig.suptitle('M0: age + sex + education | ADNI4 FBP paired cohort | n = 293',fontsize=14)
    fig.savefig(out/'M0_evaluation.png',dpi=170)
    fig.savefig(out/'M0_evaluation.pdf')
    plt.close(fig)
    versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
              'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__,'joblib':joblib.__version__}
    (out/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items() if k!='python')+'\n')
    validations={'unique_patients':True,'folds_match_preexisting_manifest':True,'exactly_three_whitelisted_predictors':True,
                 'one_held_out_prediction_per_patient':True,'outer_train_test_ids_disjoint':True,
                 'all_inner_splits_exclude_outer_test':True,'scaler_matches_outer_training_statistics':True,
                 'no_convergence_warning':True,'manual_probability_matches_pipeline':True,
                 'manual_auc_matches_library':True,'saved_models_reproduce_predictions':True}
    results={'model':'M0','status':'completed_internal_cross_validation','n':293,'CN':190,'MCI':103,
             'features':FEATURES,'metrics':overall,'confusion_matrix_actual_rows_predicted_cols':cm.tolist(),
             'fold_auc_mean':float(np.mean([r['roc_auc'] for r in fold_stats])),
             'fold_auc_sd':float(np.std([r['roc_auc'] for r in fold_stats],ddof=1)),
             'training_prevalence_only_brier':brier_score_loss(y,prior),
             'fixed_threshold':.5,'validation_checks':validations,'versions':versions,
             'external_validation':False,'image_cohort_status':'Tabular cohort only; exact usable image cohort still pending',
             'script_sha256':sha(Path(__file__))}
    (out/'M0_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    auc_ci=metric_table[metric_table.metric.eq('roc_auc')].iloc[0]
    def pct(x):return f'{x*100:.1f}%'
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M0 人口学基线结果</title><style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1060px;margin:40px auto;padding:0 24px;color:#243540;line-height:1.8}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:30px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #dde4e8;text-align:left}}th{{background:#eef5f7}}.lead{{background:#eef5f7;padding:20px}}img{{max-width:100%}}code{{overflow-wrap:anywhere}}</style>
<h1>M0：年龄、性别、教育年限基线</h1><p>2026-11-06 · ADNI4 FBP 配对队列 · 已完成内部五折交叉验证</p>
<p class="lead">293人（CN190、MCI103），只输入年龄、性别和教育年限。ROC AUC为<b>{overall['roc_auc']:.3f}</b>，固定预测的患者级bootstrap近似95%区间为<b>{auc_ci.conditional_ci_low:.3f}–{auc_ci.conditional_ci_high:.3f}</b>。阈值0.5时识别出<b>{cm[1,1]}/103名MCI</b>，正确识别<b>{cm[0,0]}/190名CN</b>。结果是后续血液、PET和融合模型的比较起点。</p>
<h2>我们怎样得到这个结果</h2><p>使用预先固定的五份患者划分；每轮四份训练、一份评价。在训练部分内部再做三折验证，从C=0.1、1、10中选择逻辑回归正则化强度。年龄与教育年限的标准化也在每次训练部分内部完成，性别保持0/1编码。无插补、无类别重加权、无阈值调优。模型不接触血液、PET、认知量表、患者编号、站点或批次作为输入。每名患者的最终评价预测都来自未用该患者训练的模型。</p>
<h2>参与者基本资料</h2>{pd.DataFrame(descriptions).to_html(index=False,border=0,float_format=lambda x:f'{x:.2f}')}
<p>age为按唯一出生月份估算的抽血时年龄，female为女性编码人数，education为教育年限。表中为本次293名完整资料者；不代表全部ADNI参与者。</p>
<h2>模型表现</h2><table><tr><th>指标</th><th>M0</th><th>全部猜CN</th><th>如何理解</th></tr>
<tr><td>ROC AUC</td><td>{overall['roc_auc']:.3f}</td><td>无信息恒定评分参考为0.5</td><td>对MCI与CN的排序区分能力，不是准确率</td></tr>
<tr><td>准确率</td><td>{pct(overall['accuracy'])}</td><td>{pct(dummy['accuracy'])}</td><td>所有参与者中预测正确的比例</td></tr>
<tr><td>平衡准确率</td><td>{pct(overall['balanced_accuracy'])}</td><td>50.0%</td><td>两组识别率的平均，避免多数类掩盖少数类</td></tr>
<tr><td>MCI敏感度</td><td>{pct(overall['sensitivity_MCI'])}</td><td>0.0%</td><td>103名MCI中识别出的比例</td></tr>
<tr><td>CN特异度</td><td>{pct(overall['specificity_CN'])}</td><td>100.0%</td><td>190名CN中正确识别的比例</td></tr>
<tr><td>平均精确率 AP</td><td>{overall['average_precision']:.3f}</td><td>—</td><td>综合精确率与召回；本队列MCI比例为{np.mean(y):.3f}</td></tr>
<tr><td>Brier分数</td><td>{overall['brier_score']:.3f}</td><td>—</td><td>概率误差，越低越好；仅使用各训练折MCI比例的参照为{brier_score_loss(y,prior):.3f}</td></tr></table>
<img src="M0_evaluation.png" alt="M0的ROC、混淆矩阵、校准和概率分布">
<h2>每一折的结果</h2>{pd.DataFrame(fold_stats)[['fold','train_n','test_n','test_CN','test_MCI','selected_C','roc_auc','balanced_accuracy']].to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')}
<p>五折AUC均值为{results['fold_auc_mean']:.3f}，标准差为{results['fold_auc_sd']:.3f}；与全部折外预测合并的AUC不是同一个统计量。各折训练集有重叠，不能把五折视为五次独立研究。</p>
<h2>怎样解释，下一步做什么</h2><p>M0只刻画人口学资料与当前临床CN/MCI分组的预测关联，不证明年龄、性别或教育导致疾病，也不是AD临床诊断模型。阈值0.5是预先规定的，不能因为这次漏检多就用这批评价患者重新挑一个更好看的阈值。后续M1在同一划分加入四项血液指标，才可以公平观察额外信息的价值。</p>
<p>本结果没有独立外部验证。bootstrap区间只反映固定折外预测下的患者重采样波动，没有重新训练全部模型，不能涵盖训练过程与划分的全部不确定性。当前主队列仍有诊断日期、站点/批次及原始影像核查边界；本次未开展全部预定敏感性分析。若最终合格图像患者减少，必须在共同图像队列上重新运行M0等对照。</p>
<h2>可复现与核查</h2><p>已验证名单与原五折划分一致、每人只评价一次、所有内层划分均不含外层评价者、标准化参数只来自训练数据、概率与手算一致、AUC与逐对比较一致、模型保存后预测一致，且训练无收敛警告。保存了五个折模型、逐患者预测、调参记录、版本及输入哈希。没有把全体拟合的训练成绩作为验证成绩。</p>
<p><a href="M0_metrics.csv">性能与条件置信区间</a> · <a href="M0_demographics_table.csv">基本资料表</a> · <a href="M0_fold_metrics.csv">各折结果</a> · <a href="M0_evaluation.pdf">图表PDF</a>。患者级输入、预测及折模型在本地restricted目录内。</p>
<p>实现依据：<a href="https://scikit-learn.org/stable/common_pitfalls.html">scikit-learn预处理与泄漏说明</a>；<a href="https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html">正则化逻辑回归</a>。数据与指标来自本地实际运行。</p></html>'''
    (out/'M0_Report.html').write_text(report,encoding='utf-8')
    shutil.copy2(Path(__file__),out/'run_m0.py')
    print(json.dumps({'metrics':overall,'auc_conditional_ci':[auc_ci.conditional_ci_low,auc_ci.conditional_ci_high],
                      'confusion_matrix':cm.tolist(),'folds':fold_stats,'report':str(out/'M0_Report.html')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--folds',type=Path,required=True)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--bootstrap',type=int,default=2000)
    main(parser.parse_args())
