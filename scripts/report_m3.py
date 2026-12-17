"""Create aggregate M3 results report and scientific comparison figures."""
from pathlib import Path
import json
import os
import shutil
import numpy as np
import pandas as pd
cache=Path(__file__).resolve().parent/'.mplconfig';cache.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(cache))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

OUT=Path('outputs/M3_Fusion_v01')
r=json.loads((OUT/'M3_results.json').read_text());primary=r['primary'];m=primary['metrics']
est=pd.read_csv(OUT/'model_metrics.csv');delta=pd.read_csv(OUT/'paired_differences.csv')
folds=pd.read_csv(OUT/'paired_fold_auc.csv');sens=pd.read_csv(OUT/'sensitivity_summary.csv')
p=pd.read_csv(OUT/'restricted/paired_oof_predictions.csv');y=p.target_mci.to_numpy()
trans=pd.read_csv(OUT/'prediction_transitions.csv')
coef=pd.read_csv(OUT/'coefficient_stability.csv')
corr=pd.read_csv(OUT/'blood_pet_correlations.csv').set_index('feature')
auc=delta[delta.metric.eq('roc_auc')].set_index('comparison')
ci=auc.loc['M3_minus_M1'];ci2=auc.loc['M3_minus_M2']
assert ci.conditional_ci_low<0<ci.conditional_ci_high
colors={'M0':'#89939f','M1':'#117c83','M2':'#bc7025','M3':'#a23c7d','CN':'#307eaa','MCI':'#d89432'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,axs=plt.subplots(2,3,figsize=(15,8.5),layout='constrained')
for model in ['M0','M1','M2','M3']:
    fpr,tpr,_=roc_curve(y,p['p_MCI_'+model])
    axs[0,0].plot(fpr,tpr,lw=2,color=colors[model],ls='--' if model=='M3' else '-',label=f'{model}: {m[model]["roc_auc"]:.3f}')
axs[0,0].plot([0,1],[0,1],'--',color='#aaa',lw=1)
axs[0,0].set(title='A. ROC: identical held-out patients',xlabel='False positive rate',ylabel='MCI sensitivity',xlim=(0,1),ylim=(0,1))
axs[0,0].legend(loc='lower right')
axs[0,1].bar(folds.fold,folds.M3_minus_M1,color=[colors['M1'] if v>1e-8 else colors['M3'] for v in folds.M3_minus_M1])
axs[0,1].axhline(0,color='#888',lw=1)
axs[0,1].set(title='B. M3 minus M1: fold-level AUC',xlabel='Fixed outer fold',ylabel='AUC difference',xticks=range(1,6),ylim=(-.035,.015))
cm=np.array(primary['confusion_matrices']['M3'])
axs[0,2].imshow(cm,cmap='PuRd',vmin=0,vmax=190)
for i in range(2):
    for j in range(2):axs[0,2].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=25,color='white' if cm[i,j]>95 else '#243540')
axs[0,2].set(title='C. M3 confusion counts (same as M1)',xlabel='Predicted at threshold 0.5',ylabel='Actual',xticks=[0,1],xticklabels=['CN','MCI'],yticks=[0,1],yticklabels=['CN','MCI'])
for j,name in enumerate(['M3_minus_M1','M3_minus_M2']):
    v=auc.loc[name]
    axs[1,0].errorbar(v.delta,j,xerr=[[v.delta-v.conditional_ci_low],[v.conditional_ci_high-v.delta]],fmt='o',capsize=5,color=colors['M3'],lw=2)
axs[1,0].axvline(0,ls='--',color='#999')
axs[1,0].set(yticks=[0,1],yticklabels=['M3 minus M1','M3 minus M2'],ylim=(-.6,1.6),
    title='D. Paired AUC differences',xlabel='Difference; conditional 95% bootstrap interval')
for label in [0,1]:
    g=y==label
    axs[1,1].scatter(p.loc[g,'p_MCI_M1'],p.loc[g,'p_MCI_M3'],s=18,alpha=.6,
                     color=colors['MCI' if label else 'CN'],label='MCI' if label else 'CN')
axs[1,1].plot([0,1],[0,1],'--',color='#888')
axs[1,1].axvline(.5,lw=.7,color='#bbb');axs[1,1].axhline(.5,lw=.7,color='#bbb')
axs[1,1].set(title='E. Individual held-out probabilities',xlabel='M1 blood model',ylabel='M3 fusion model',xlim=(0,1),ylim=(0,1));axs[1,1].legend()
rows=[('Primary: n=293',ci.delta,ci.conditional_ci_low,ci.conditional_ci_high)]
for label,name in [('Exclude Batch3: n=212','exclude_batch3'),('Concordant diagnoses: n=285','both_diagnoses_90d')]:
    v=sens[sens.analysis.eq(name)].iloc[0]
    rows.append((label,v.M3_minus_M1_delta,v.M3_minus_M1_low,v.M3_minus_M1_high))
for j,(label,value,low,high) in enumerate(rows):
    axs[1,2].errorbar(value,j,xerr=[[value-low],[high-value]],fmt='o',capsize=4,color=colors['M3'])
axs[1,2].axvline(0,ls='--',color='#999')
axs[1,2].set(title='F. M3 minus M1: sensitivity analyses',yticks=range(3),yticklabels=[x[0] for x in rows],ylim=(-.5,2.5),xlabel='AUC difference; conditional 95% interval')
fig.suptitle('M3 fusion: no clear gain over M1 in the current global-SUVR model | n=293',fontsize=15)
fig.savefig(OUT/'M3_Fusion_evaluation.png',dpi=180);fig.savefig(OUT/'M3_Fusion_evaluation.pdf');plt.close(fig)

cal=[]
for model in ['M0','M1','M2','M3']:
    probs=p['p_MCI_'+model]
    g=pd.DataFrame({'bin':pd.qcut(probs,5,duplicates='drop'),'p':probs,'y':y}).groupby('bin',observed=True).agg(
        n=('y','size'),mean_predicted=('p','mean'),observed_MCI=('y','mean')).reset_index()
    g['model']=model;cal.append(g)
pd.concat(cal).to_csv(OUT/'calibration_bins.csv',index=False,encoding='utf-8-sig')
def tbl(d):return d.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}')
def pct(v):return f'{100*v:.1f}%'
labels={'roc_auc':'ROC AUC','accuracy':'准确率','balanced_accuracy':'平衡准确率','sensitivity_MCI':'MCI敏感度',
        'specificity_CN':'CN特异度','f1_MCI':'MCI F1','average_precision':'平均精确率AP','brier_score':'Brier误差↓','log_loss':'对数损失↓'}
metric_rows=[]
for metric,label in labels.items():
    fmt=pct if metric in ['accuracy','balanced_accuracy','sensitivity_MCI','specificity_CN'] else lambda x:f'{x:.4f}'
    row={'指标':label,**{n:fmt(m[n][metric]) for n in ['M0','M1','M2','M3']}}
    v=delta[(delta.comparison=='M3_minus_M1')&(delta.metric==metric)].iloc[0]
    row['M3−M1差值']=f'{v.delta:+.4f}';row['差值条件95%区间']=f'{v.conditional_ci_low:+.4f} 至 {v.conditional_ci_high:+.4f}'
    metric_rows.append(row)
petcoef=coef[coef.feature=='SUMMARY_SUVR'].iloc[0]
changed=int(p.prediction_M1.ne(p.prediction_M3).sum())
sens_table=sens[['analysis','n','M1_auc','M2_auc','M3_auc','M3_minus_M1_delta','M3_minus_M1_low','M3_minus_M1_high']].copy()
sens_table.analysis=sens_table.analysis.map({'exclude_batch3':'排除带备注Batch3','both_diagnoses_90d':'两端诊断90天内一致'})
sens_table.columns=['分析','人数','M1 AUC','M2 AUC','M3 AUC','M3−M1','区间下限','区间上限']
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M3 血液＋PET融合结果</title><style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#243540;line-height:1.8}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}}td,th{{padding:9px;border-bottom:1px solid #dde4e8;text-align:left}}th{{background:#f7edf4}}.lead{{background:#f7edf4;padding:20px;border-left:5px solid #a23c7d}}.note{{background:#eef5f7;padding:18px}}img{{max-width:100%;height:auto}}a{{color:#176b7b}}code{{overflow-wrap:anywhere}}</style>
<h1>M3：在血液模型上加入总体PET，是否进一步改善分类？</h1>
<p>2026-11-06 · 同一293名ADNI4 FBP参与者（CN190、MCI103）· 已完成主分析、两项匹配敏感性分析及独立数值复核</p>
<div class="lead"><b>当前没有观察到总体SUVR加入血液后的明确增益。</b><br>M1 AUC {m['M1']['roc_auc']:.4f} → M3 AUC <b>{m['M3']['roc_auc']:.4f}</b>；差值{ci.delta:+.4f}，配对条件95%区间{ci.conditional_ci_low:+.4f}至{ci.conditional_ci_high:+.4f}。区间跨0，不能断言融合可靠地更好或更差，也不是等效性证明。M3相对M2的AUC增量为{ci2.delta:+.4f}，说明这次融合仍主要表现为血液加入PET后改善，而非总体PET加入血液后继续改善。</div>
<h2>1. 这次做了什么</h2><p>M0为人口学；M1为人口学＋四项血液；M2为人口学＋总体SUVR；M3为人口学＋四项血液＋总体SUVR。M3使用8个预先列明的预测变量，沿用L2逻辑回归，没有运行CNN、影像脑区模型或非线性交互模型。</p>
<p>患者、标签及五个外层划分与M1完全一致，内层三折名单也一致。血液四指标先log2，年龄、教育及log血液在训练折内标准化；新增的SUVR同样只在训练折内标准化。性别保留0/1。C仍从0.1、1、10按内层AUC选择；不改变类别权重、缺失处理、极端值规则或0.5分类阈值。M0–M2沿用之前保存的模型和折外预测，已逐一复现；全部既有结果文件的校验值保持不变。</p>
<h2>2. 模型比较</h2>{tbl(pd.DataFrame(metric_rows))}
<p>上表分类率差值以0–1比例报告，例如0.01相当于1个百分点。AUC与准确率含义不同；AUC比较预测排序，准确率等分类指标依赖固定0.5阈值。M3的平均精确率、Brier误差与对数损失点估计也未优于M1。</p>
<img src="M3_Fusion_evaluation.png" alt="四模型ROC、各折融合增量、混淆矩阵、配对区间、逐患者概率与敏感性分析">
<h2>3. 用人数解释</h2><p>M1与M3在0.5阈值下都正确识别53/103名MCI，漏掉50名；都正确识别168/190名CN，误报22名。准确率均为75.4%，平衡准确率均为69.9%。</p>
<p>这不是逐个患者的所有预测都相同：M3纠正了1名CN的误报，同时把另一名原本正确的CN误报；MCI的分类没有变化。共{changed}人跨过分类阈值，其余人的预测概率虽可改变但未改变二分类结果。总体混淆矩阵相同，因此准确率、敏感度和特异度相同。</p>
{tbl(trans[trans.comparator.eq('M1')])}
<h2>4. 为什么融合可能没有进一步提升</h2><p>当前总体SUVR与log2(p-tau217)在293人中的Pearson相关系数约为{corr.loc['pT217_F','SUMMARY_SUVR']:.3f}。这一描述性结果与两类指标包含部分重叠信息的解释相容，但不能证明没有互补信息，也不是因果或机制结论。</p>
<p>在加入四项血液后，PET系数在五个模型中仍为正（每个训练集标准差的系数约{petcoef.min_coefficient:.3f}至{petcoef.max_coefficient:.3f}），因此模型确实读取并使用了PET变量；然而非零系数不保证改善未参与训练患者的预测。主分析的增益缺失不能归结为PET列未接入。</p>
<p>此外，M3只使用一个总体PET数值和加性逻辑回归。它没有检验脑区空间分布，也没有检验复杂非线性交互。当前结论应限制为“在这批ADNI4完整资料参与者和此验证方案中，新增总体FBP SUV​​R没有显示出相对血液模型的明确增益”。不能推广为“PET无用”或“所有融合方法都不会有效”。</p>
<h2>5. 各折与敏感性分析</h2>{tbl(folds)}
<p>与M1相比，M3一折略高、两折下降、两折AUC相同（忽略浮点舍入误差）。没有一致的逐折改善。外层训练集相互重叠，这些折不能当作五项独立研究。</p>
{tbl(sens_table)}
<p>排除Batch3后差值约−0.0012；两端诊断一致条件下差值约+0.0039；两者区间都跨0，仍未显示稳定增益。每项敏感性分析是在对应子集中训练M3，并与此前在完全相同子集重新训练的M0/M1/M2比较，没有使用全队列模型代替子集对照。</p>
<h2>6. 不确定性与解释边界</h2><p class="note">差值区间来自2000次按真实类别分层、对同一患者四模型预测一起重采样的bootstrap。预测固定为本次折外预测；没有每次重新训练，因此区间不包含完整训练变异、模型选择变异或站点聚集不确定性。当前没有外部或站点独立验证，亦未开展正式等效性检验。“区间跨0”支持谨慎表述，不能证明两模型在所有场景中完全等价。</p>
<p>使用独立的数组运算版本重做主分析：不调用原Pipeline/GridSearchCV，手动在每个内层训练集计算标准化、比较C，再重训外层模型。五个C选择一致，293人的预测概率最大绝对差小于1e−8，AUC和混淆矩阵完全复现。原始血液与PET的患者、日期、数值、影像标识和质控条件也核对通过。</p>
<h2>7. 对项目主线的意义</h2><p>现阶段以M1作为较强的定量参照，保留M3这个没有明确提升的结果。下一步影像网络应回答更具体的问题：<b>PET的空间分布能否提供总体SUVR没有带来的预测信息？</b>先完成选定患者的影像可用性与预处理核对；若影像队列变小，必须在相同影像可用患者中重新运行M1/M3作公平比较。不要根据这次结果反复改划分或阈值来追求融合领先。</p>
<h2>8. 文件</h2><p><a href="model_metrics.csv">四模型性能与区间</a> · <a href="paired_differences.csv">配对差值</a> · <a href="paired_fold_auc.csv">各折AUC</a> · <a href="sensitivity_summary.csv">敏感性分析</a> · <a href="M3_Fusion_evaluation.pdf">比较图PDF</a> · <a href="validation_checks.json">验证记录</a> · <a href="independent_verification.json">独立复核</a></p>
<p>restricted子目录保存逐患者预测、五折模型、输入快照和内层划分；其余文件记录参数、调参过程、标准化统计、系数和源文件校验值。所有结果来自真实数据运行，尚未训练图像神经网络。</p></html>'''
(OUT/'M3_Report.html').write_text(html,encoding='utf-8')
versions=json.loads((OUT/'runtime_versions.json').read_text());versions['matplotlib']=matplotlib.__version__
(OUT/'runtime_versions.json').write_text(json.dumps(versions,indent=2))
(OUT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items() if k!='python')+'\n')
(OUT/'REPRODUCE.txt').write_text('Run from the original project workspace with existing FBP_ADNI4_Project_v01 and M0/M1/M2 results available.\npython scripts/run_m3.py\npython scripts/verify_m3.py\npython scripts/report_m3.py\n\nThe same inner and outer patient partitions are verified. Models/patient predictions remain local under restricted.\n')
shutil.copy2(__file__,OUT/'report_m3.py')
print(json.dumps({'report':str(OUT/'M3_Report.html'),'changed_classifications':changed,
                  'delta_auc':float(ci.delta),'conditional_interval':[float(ci.conditional_ci_low),float(ci.conditional_ci_high)]},ensure_ascii=False))
