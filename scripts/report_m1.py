"""Aggregate report and figures for the completed M1 run; does not fit models."""
from pathlib import Path
import json
import shutil
import os
import numpy as np
import pandas as pd
CACHE=Path(__file__).resolve().parent/'.mplconfig'
CACHE.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(CACHE))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_curve, precision_recall_curve

OUT=Path('outputs/M1_Blood_v01')
results=json.loads((OUT/'M1_results.json').read_text())
primary=results['primary']
comparison=pd.read_csv(OUT/'M0_vs_M1_metrics.csv')
paired=pd.read_csv(OUT/'restricted/paired_oof_predictions.csv')
folds=pd.read_csv(OUT/'paired_fold_auc.csv')
sensitivity=pd.read_csv(OUT/'sensitivity_summary.csv')
coef=pd.read_csv(OUT/'coefficients_by_fold.csv')
stability=pd.read_csv(OUT/'coefficient_stability.csv')
descriptive=pd.read_csv(OUT/'blood_descriptives.csv')
inputs=pd.read_csv(OUT/'restricted/input_snapshot.csv')
cohort=pd.read_csv('outputs/FBP_ADNI4_Project_v01/restricted/cohort_293_with_provenance.csv')
trainfolds=pd.read_csv(OUT/'M1_fold_metrics.csv')
assert paired.RID.is_unique and len(paired)==293
assert (folds.delta_auc>0).all()
colors={'M0':'#64748b','M1':'#117c83','CN':'#307eaa','MCI':'#d89432'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.facecolor':'white'})

fig,axs=plt.subplots(2,3,figsize=(14,8.5),layout='constrained')
for model in ['M0','M1']:
    y=paired.target_mci.to_numpy();p=paired['p_MCI_'+model].to_numpy()
    fpr,tpr,_=roc_curve(y,p)
    axs[0,0].plot(fpr,tpr,lw=2,color=colors[model],label=f'{model}: AUC {primary[model]["roc_auc"]:.3f}')
    prec,rec,_=precision_recall_curve(y,p)
    axs[1,0].plot(rec,prec,lw=2,color=colors[model],label=f'{model}: AP {primary[model]["average_precision"]:.3f}')
axs[0,0].plot([0,1],[0,1],'--',color='#aaa',lw=1)
axs[0,0].set(xlabel='False positive rate',ylabel='MCI sensitivity',title='A. ROC: held-out patient predictions',xlim=(0,1),ylim=(0,1))
axs[0,0].legend(loc='lower right')
axs[1,0].axhline(paired.target_mci.mean(),ls='--',color='#aaa',label='MCI prevalence')
axs[1,0].set(xlabel='Recall (MCI sensitivity)',ylabel='Precision (MCI)',title='D. Precision-recall',xlim=(0,1),ylim=(0,1))
axs[1,0].legend(loc='lower left')
for ax,model,title in [(axs[0,1],'M0','B. M0: fixed threshold 0.5'),(axs[0,2],'M1','C. M1: fixed threshold 0.5')]:
    cm=np.array(primary['confusion_matrices_actual_rows_predicted_columns'][model])
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=190)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=24,
                    color='white' if cm[i,j]>95 else '#213440')
    ax.set(xticks=[0,1],xticklabels=['CN','MCI'],yticks=[0,1],yticklabels=['CN','MCI'],
           xlabel='Predicted',ylabel='Actual',title=title)
for model in ['M0','M1']:
    axs[1,1].plot(folds.fold,folds['roc_auc_'+model],'o-',color=colors[model],label=model)
axs[1,1].set(xticks=range(1,6),ylim=(.45,.95),xlabel='Outer fold',ylabel='ROC AUC',title='E. Paired comparison in each fold')
axs[1,1].legend()
calibration=[]
for model in ['M0','M1']:
    p=paired['p_MCI_'+model]
    groups=pd.qcut(p,5,duplicates='drop')
    g=pd.DataFrame({'bin':groups,'p':p,'y':paired.target_mci}).groupby('bin',observed=True).agg(
        n=('y','size'),mean_predicted=('p','mean'),observed_MCI=('y','mean')).reset_index()
    g['model']=model;calibration.append(g)
    axs[1,2].plot(g.mean_predicted,g.observed_MCI,'o-',color=colors[model],label=model)
axs[1,2].plot([0,1],[0,1],'--',color='#aaa',lw=1)
axs[1,2].set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed MCI fraction',
             title='F. Calibration: five quantile bins')
axs[1,2].legend()
fig.suptitle('M1 adds four blood biomarkers to M0 | same 293 participants and five outer folds',fontsize=15)
fig.savefig(OUT/'M0_vs_M1_evaluation.png',dpi=180)
fig.savefig(OUT/'M0_vs_M1_evaluation.pdf')
plt.close(fig)
pd.concat(calibration).to_csv(OUT/'calibration_bins.csv',index=False,encoding='utf-8-sig')

fields=['pT217_F','AB42_AB40_F','NfL_F','GFAP_F']
labels=['p-tau217','A-beta 42/40','NfL','GFAP']
fig,axs=plt.subplots(1,4,figsize=(13,4.2),layout='constrained')
for ax,f,label in zip(axs,fields,labels):
    vals=[inputs.loc[inputs.target_mci.eq(k),f] for k in [0,1]]
    bp=ax.boxplot(vals,tick_labels=['CN','MCI'],patch_artist=True,showfliers=True,
                  medianprops={'color':'#111','linewidth':1.7},flierprops={'markersize':3,'alpha':.5})
    for patch,color in zip(bp['boxes'],[colors['CN'],colors['MCI']]):patch.set_facecolor(color);patch.set_alpha(.6)
    ax.set_yscale('log',base=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value,position:f'{value:g}'))
    ax.set(title=label,ylabel='Ratio (log2 axis)' if f=='AB42_AB40_F' else 'pg/mL (log2 axis)')
fig.suptitle('Observed blood values | CN 190, MCI 103 | no outlier deletion',fontsize=14)
fig.savefig(OUT/'blood_distributions.png',dpi=180)
fig.savefig(OUT/'blood_distributions.pdf')
plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
for fold in range(1,6):
    g=coef[coef.fold.eq(fold)].set_index('feature').loc[fields]
    ax.scatter(g.coefficient,np.arange(4)+(fold-3)*.07,label=f'Fold {fold}',s=36)
ax.axvline(0,color='#888',ls='--')
ax.set(yticks=range(4),yticklabels=labels,xlabel='Regularized coefficient per training SD of log2 value',
       title='Blood coefficient stability | conditional associations, not causal effects')
ax.invert_yaxis();ax.legend(ncols=5,loc='upper center',bbox_to_anchor=(.5,-.22),fontsize=9,frameon=False)
fig.savefig(OUT/'blood_coefficients.png',dpi=180)
fig.savefig(OUT/'blood_coefficients.pdf')
plt.close(fig)

def tbl(df):return df.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:.3f}')
def pct(v):return f'{v*100:.1f}%'
def metric(n):return comparison[comparison.metric.eq(n)].iloc[0]
auc=metric('roc_auc');a=primary['M0'];b=primary['M1']
metric_names={'roc_auc':'ROC AUC','accuracy':'准确率','balanced_accuracy':'平衡准确率','sensitivity_MCI':'MCI敏感度',
              'specificity_CN':'CN特异度','f1_MCI':'MCI F1','average_precision':'平均精确率 AP',
              'brier_score':'Brier概率误差（越低越好）','log_loss':'对数损失（越低越好）'}
metrics_display=[]
for row in comparison.itertuples():
    is_pct=row.metric in ['accuracy','balanced_accuracy','sensitivity_MCI','specificity_CN']
    fmt=pct if is_pct else lambda x:f'{x:.3f}'
    metrics_display.append({'指标':metric_names[row.metric],'M0':fmt(row.M0),'M1':fmt(row.M1),
        'M1近似95%区间':f'{fmt(row.M1_ci_low)}–{fmt(row.M1_ci_high)}',
        'M1−M0':f'{row.delta_M1_minus_M0*100:+.1f}个百分点' if is_pct else f'{row.delta_M1_minus_M0:+.3f}'})
sens_display=sensitivity[['analysis','n','CN','MCI','M0_auc','M1_auc','delta_auc','delta_ci_low','delta_ci_high']].copy()
sens_display.analysis=sens_display.analysis.map({'exclude_batch3':'排除Batch 3','both_diagnoses_90d':'配对两端90天内诊断一致'})
sens_display.columns=['分析','人数','CN','MCI','M0 AUC','M1 AUC','AUC增量','增量区间下限','增量区间上限']
coef_display=stability[stability.feature.isin(fields)].copy()
coef_display.feature=coef_display.feature.map(dict(zip(fields,labels)))
coef_display.columns=['血液指标','平均系数','最小系数','最大系数','正向折数（共5折）']
demo=[]
for label,g in cohort.groupby('label'):
    demo.append({'组别':label,'人数':len(g),'平均年龄':g.age_at_blood_years_approx.mean(),
                 '女性人数':int(g.sex_female.sum()),'平均教育年限':g.education_years.mean()})
source_config=json.loads((OUT/'run_config.json').read_text())
table_metrics=tbl(pd.DataFrame(metrics_display))
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M1 血液模型与M0比较</title><style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#243540;line-height:1.8}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:34px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:18px 0}}td,th{{padding:9px;border-bottom:1px solid #dde4e8;text-align:left}}th{{background:#eef5f7}}.lead{{background:#eaf5f5;padding:20px;border-left:5px solid #117c83}}.note{{background:#fff4df;padding:18px}}img{{max-width:100%;height:auto}}code{{overflow-wrap:anywhere}}a{{color:#176b7b}}</style>
<h1>M1：加入血液指标后，是否优于人口学基线？</h1>
<p>2026-11-06 · ADNI4 FBP配对队列 · 已完成内部五折验证及两项预定敏感性分析</p>
<div class="lead"><b>在当前队列和固定验证方案下，加入血液指标带来了较一致的预测增益。</b><br>
同一293人（CN190、MCI103），M0 AUC <b>{a['roc_auc']:.3f}</b>，M1 AUC <b>{b['roc_auc']:.3f}</b>；增加<b>{auc.delta_M1_minus_M0:.3f}</b>，配对患者bootstrap的条件近似95%区间为<b>{auc.delta_ci_low:.3f}–{auc.delta_ci_high:.3f}</b>。五个验证折均提高，排除Batch 3和收紧诊断一致性后仍保留增益。这些是内部验证结果，尚无外部验证。</div>
<h2>1. 实际做了什么</h2><p>M0输入年龄、性别、教育年限；M1在此基础上加入Fujirebio平台的p-tau217、Aβ42/40、NfL、GFAP，共七项变量。目标是当前CN/MCI临床分组，CN=0、MCI=1。没有输入PET、认知量表、站点、批次、访视和时间戳。</p>
<p>保留同一批患者、同一份外层五折和内层三折名单。四项血液值预先规定作log₂转换；年龄、教育和log₂血液值在每次训练内部标准化，性别保持0/1。使用L2正则化逻辑回归，从C=0.1、1、10中以内层AUC选择。没有插补、删除极端值、类别重加权或调节分类阈值。M0沿用已保存的折外预测，并通过已保存模型逐折复现核对。</p>
<h2>2. 性能与误判变化</h2>{table_metrics}
<p>AUC衡量排序区分能力，0.745不是74.5%的准确率。固定阈值0.5下，M1准确率为{pct(b['accuracy'])}；平衡准确率为{pct(b['balanced_accuracy'])}。Brier和对数损失下降说明总体概率预测误差减小，不能单凭这一点声称概率已充分校准。</p>
<img src="M0_vs_M1_evaluation.png" alt="M0与M1的ROC、混淆矩阵、PR曲线、各折AUC及校准比较">
<p><b>用人数理解：</b>103名MCI中，M0识别10人、漏掉93人；M1识别53人、漏掉50人。190名CN中，误报从12人增至22人。因此净增加43名被识别的MCI，同时净增加10名CN误报。这个变化发生在相同阈值下，不是通过降低M1阈值获得的。</p>
<p>逐患者看，M1纠正了M0的54个错误（45名MCI、9名CN），也把M0原本正确的21人判错（2名MCI、19名CN）；总正确人数净增加33。M1仍漏掉约一半MCI，不能视为可直接使用的临床分类器。若以后研究其他阈值，应在训练部分选择，并对两模型公平评价。</p>
<h2>3. 增益是否集中在某一折</h2>{tbl(folds)}
<p>M1五折AUC均值为{results['fold_auc_M1_mean']:.3f}，折间标准差为{results['fold_auc_M1_sd']:.3f}；合并全部折外预测的AUC为{b['roc_auc']:.3f}，两者是不同统计量。各折训练患者有重叠，不能把五折当成五个独立研究。</p>
<h2>4. 两项预定敏感性分析</h2>{tbl(sens_display)}
<p>两项检查均在各自相同的患者子集中重新训练M0和M1，沿用原外层折号及内层规则。排除81名带Batch 3备注者后，M1仍约为0.745；收紧两端诊断一致性后约为0.738。结果支持增益并非只由这批标记样本或较宽诊断匹配条件造成，但没有排除所有站点、批次或选择偏倚。</p>
<p>Batch 3官方方法说明报告进一步验证后释放，因此主分析保留并标记，而不是默认判为无效。配对两端诊断一致的285人、排除Batch 3的212人是分别定义的分析集合，人数不能相加。</p>
<h2>5. 血液分布和模型关联</h2><img src="blood_distributions.png" alt="四项血液指标按CN与MCI的分布，纵轴为log2尺度">
{tbl(descriptive)}
<p>全部血液值已按原始源行与RID核对，未发生连接或转录错误；这不证明极端数值的生物学/测量有效性。主分析保留且使用预先规定的log₂变换，没有根据模型分数选删样本。</p>
<img src="blood_coefficients.png" alt="四种血液指标在五折中的标准化逻辑回归系数">
{tbl(coef_display)}
<p>p-tau217在五折中均为正向，且在四项经过标准化的血液指标中系数最大；NfL、GFAP也均为正向。Aβ42/40系数较小，五折中一折改变方向。这说明在当前七变量模型中各指标的条件关联表现不同，不能据此证明哪个指标独立造成了全部增益，也不能把Aβ42/40判为没有生物学价值。相关特征会共享预测信息，系数也受到正则化与样本构成影响；本次没有做逐指标增益检验。</p>
<p>人口学系数同样只适用于当前选择后的队列。年龄在这五折M1中均为负系数，不应解释为年龄升高具有保护作用；这里同时存在招募、完整资料筛选及其他变量调整。</p>{tbl(pd.DataFrame(demo))}
<h2>6. 证据边界与下一步</h2>
<p class="note">2000次bootstrap对同一患者的M0/M1固定折外预测成对重采样，并保持CN/MCI数量，区间条件于这次划分和训练结果。它未在每次重采样中重新训练所有模型，不能涵盖模型选择、训练样本及站点聚集带来的全部不确定性。区间不跨0支持本次内部比较中的正向增益，不等于外部人群已验证，也不是正式临床效用证明。</p>
<p>当前样本是有FBP配对且资料完整的ADNI4参与者，不能直接推广为普通人群血液筛查性能。尚未进行站点独立验证、REGISTRY优先日期口径比较、全面极端值影响分析或外部验证。原始影像可用性仍在后续工作范围内；如图像队列缩小，所有对照须在共同患者上重跑。</p>
<p><b>当前可以作出的结论：</b>血液信息在当前293人中，提供了超出年龄、性别和教育的CN/MCI分类信息；M1已经形成后续模型需要比较的血液基线。接下来按既定顺序做M2（人口学＋PET总体SUVR），再做M3（人口学＋血液＋SUVR），检验PET在血液基础上是否继续增加信息。M4血液MLP及图像CNN分支按后续计划推进，不因本次结果提前更换算法或调分组。</p>
<h2>7. 保存与可复现</h2>
<p>已保存训练前参数、输入校验值、五折模型、内层调参记录、标准化检查、系数、逐患者成对预测、两项敏感性分析及图表。核查了源数据一致性、患者/内外层划分一致、训练与评价无交叉、每人恰好一次折外预测、手算概率/AUC一致、保存模型预测可复现、M0原指标和bootstrap区间复现，训练没有收敛警告。</p>
<p><a href="M0_vs_M1_metrics.csv">完整性能与差值区间</a> · <a href="paired_fold_auc.csv">各折比较</a> · <a href="sensitivity_summary.csv">敏感性分析</a> · <a href="blood_descriptives.csv">血液描述统计</a> · <a href="M0_vs_M1_evaluation.pdf">比较图PDF</a> · <a href="validation_checks.json">验证记录</a></p>
<p>主分析仅使用七项白名单输入；患者级数据和折模型保存在restricted目录，敏感性分析有独立子目录。原始database和M0结果未改写。</p>
<p>实现参考：<a href="https://scikit-learn.org/stable/common_pitfalls.html">scikit-learn预处理和泄漏说明</a>、<a href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html">嵌套交叉验证</a>。平台及批次依据本地ADNI_UPENN_PLASMA_FUJIREBIO_QUANTERIX_METHODS_20260807.pdf；所有指标均来自本地实际运行。</p></html>'''
(OUT/'M1_Report.html').write_text(html,encoding='utf-8')
versions=json.loads((OUT/'runtime_versions.json').read_text());versions['matplotlib']=matplotlib.__version__
(OUT/'runtime_versions.json').write_text(json.dumps(versions,indent=2))
(OUT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items() if k!='python')+'\n')
shutil.copy2(Path(__file__),OUT/'report_m1.py')
print('Created M1_Report.html, three PNG/PDF figures, calibration and runtime records.')
