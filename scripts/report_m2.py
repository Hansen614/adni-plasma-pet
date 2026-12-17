"""Aggregate figures and interpretation for the completed M2 experiment."""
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

OUT=Path('outputs/M2_PET_v01')
r=json.loads((OUT/'M2_results.json').read_text())
primary=r['primary'];m=primary['metrics']
est=pd.read_csv(OUT/'model_metrics.csv');delta=pd.read_csv(OUT/'paired_differences.csv')
folds=pd.read_csv(OUT/'paired_fold_auc.csv');sens=pd.read_csv(OUT/'sensitivity_summary.csv')
paired=pd.read_csv(OUT/'restricted/paired_oof_predictions.csv')
inputs=pd.read_csv(OUT/'restricted/input_snapshot.csv')
desc=pd.read_csv(OUT/'pet_descriptives.csv');coef=pd.read_csv(OUT/'coefficients_by_fold.csv')
colors={'M0':'#64748b','M1':'#117c83','M2':'#bc7025','CN':'#307eaa','MCI':'#d89432'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,axs=plt.subplots(2,3,figsize=(15,8.5),layout='constrained')
y=paired.target_mci.to_numpy()
for model in ['M0','M1','M2']:
    p=paired['p_MCI_'+model].to_numpy()
    fpr,tpr,_=roc_curve(y,p)
    axs[0,0].plot(fpr,tpr,lw=2,color=colors[model],label=f'{model}: AUC {m[model]["roc_auc"]:.3f}')
    axs[0,1].plot(folds.fold,folds[model+'_auc'],'o-',color=colors[model],label=model)
axs[0,0].plot([0,1],[0,1],'--',color='#aaa',lw=1)
axs[0,0].set(title='A. ROC: same held-out patients',xlabel='False positive rate',ylabel='MCI sensitivity',xlim=(0,1),ylim=(0,1))
axs[0,0].legend(loc='lower right')
axs[0,1].set(title='B. AUC in each fixed outer fold',xlabel='Outer fold',ylabel='ROC AUC',xticks=range(1,6),ylim=(.45,.95))
axs[0,1].legend()
cm=np.array(primary['confusion_matrices']['M2'])
axs[0,2].imshow(cm,cmap='Oranges',vmin=0,vmax=190)
for i in range(2):
    for j in range(2):axs[0,2].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=25,color='white' if cm[i,j]>95 else '#243540')
axs[0,2].set(title='C. M2: fixed probability threshold 0.5',xlabel='Predicted',ylabel='Actual',xticks=[0,1],xticklabels=['CN','MCI'],yticks=[0,1],yticklabels=['CN','MCI'])
contr=delta[(delta.metric=='roc_auc')&delta.comparison.isin(['M2_minus_M0','M2_minus_M1'])].reset_index(drop=True)
for j,row in enumerate(contr.itertuples()):
    axs[1,0].errorbar(row.delta,j,xerr=[[row.delta-row.conditional_ci_low],[row.conditional_ci_high-row.delta]],fmt='o',capsize=5,color=colors['M2'],lw=2)
axs[1,0].axvline(0,ls='--',color='#999')
axs[1,0].set(yticks=[0,1],yticklabels=['M2 minus M0','M2 minus M1'],ylim=(-.7,1.7),
    title='D. Paired AUC differences',xlabel='Difference; conditional 95% bootstrap interval')
vals=[inputs.loc[inputs.target_mci.eq(k),'SUMMARY_SUVR'] for k in [0,1]]
boxes=axs[1,1].boxplot(vals,tick_labels=['CN (n=190)','MCI (n=103)'],patch_artist=True,
    medianprops={'color':'#111','linewidth':1.7},flierprops={'markersize':3})
for patch,color in zip(boxes['boxes'],[colors['CN'],colors['MCI']]):patch.set_facecolor(color);patch.set_alpha(.65)
axs[1,1].set(title='E. Observed PET summary distributions',ylabel='Whole-cerebellum normalized SUVR')
cal=[]
for model in ['M0','M1','M2']:
    p=paired['p_MCI_'+model]
    g=pd.DataFrame({'bin':pd.qcut(p,5,duplicates='drop'),'p':p,'y':y}).groupby('bin',observed=True).agg(
        n=('y','size'),mean_predicted=('p','mean'),observed_MCI=('y','mean')).reset_index()
    g['model']=model;cal.append(g)
    axs[1,2].plot(g.mean_predicted,g.observed_MCI,'o-',color=colors[model],label=model)
axs[1,2].plot([0,1],[0,1],'--',color='#aaa')
axs[1,2].set(title='F. Calibration: five quantile bins',xlabel='Mean predicted probability',ylabel='Observed MCI fraction',xlim=(0,1),ylim=(0,1))
axs[1,2].legend()
fig.suptitle('M2: demographics + FBP summary SUVR | same 293 patients and five outer folds',fontsize=15)
fig.savefig(OUT/'M0_M1_M2_evaluation.png',dpi=180)
fig.savefig(OUT/'M0_M1_M2_evaluation.pdf')
plt.close(fig)
pd.concat(cal).to_csv(OUT/'calibration_bins.csv',index=False,encoding='utf-8-sig')

def tbl(d):return d.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')
def pct(v):return f'{100*v:.1f}%'
labels={'roc_auc':'ROC AUC','accuracy':'准确率','balanced_accuracy':'平衡准确率','sensitivity_MCI':'MCI敏感度',
 'specificity_CN':'CN特异度','f1_MCI':'MCI F1','average_precision':'平均精确率AP','brier_score':'Brier误差↓','log_loss':'对数损失↓'}
rows=[]
for metric,label in labels.items():
    fmt=pct if metric in ['accuracy','balanced_accuracy','sensitivity_MCI','specificity_CN'] else lambda x:f'{x:.3f}'
    row={'指标':label,**{n:fmt(m[n][metric]) for n in ['M0','M1','M2']}}
    ci=est[(est.model=='M2')&(est.metric==metric)].iloc[0]
    row['M2条件近似95%区间']=fmt(ci.conditional_ci_low)+'–'+fmt(ci.conditional_ci_high);rows.append(row)
auc=contr.set_index('comparison')
ci0=auc.loc['M2_minus_M0'];ci1=auc.loc['M2_minus_M1']
fold_count=int((folds.M2_minus_M0>0).sum())
transitions=pd.read_csv(OUT/'prediction_transitions.csv')
bothwrong=int(((paired.prediction_M1!=y)&(paired.prediction_M2!=y)).sum())
sens_table=sens[['analysis','n','M0_auc','M1_auc','M2_auc','M2_minus_M0_delta','M2_minus_M0_low','M2_minus_M0_high','M2_minus_M1_delta','M2_minus_M1_low','M2_minus_M1_high']].copy()
sens_table.analysis=sens_table.analysis.map({'exclude_batch3':'排除Batch 3','both_diagnoses_90d':'两端诊断90天内一致'})
sens_table.columns=['分析','人数','M0 AUC','M1 AUC','M2 AUC','M2−M0','区间下限','区间上限','M2−M1','区间下限','区间上限']
petcoef=coef[coef.feature=='SUMMARY_SUVR']
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M2 PET模型：与M0、M1的公平比较</title><style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#243540;line-height:1.8}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}}td,th{{padding:9px;border-bottom:1px solid #dde4e8;text-align:left}}th{{background:#f5eee5}}.lead{{background:#fff3e4;padding:20px;border-left:5px solid #bc7025}}.note{{background:#eef5f7;padding:18px}}img{{max-width:100%;height:auto}}a{{color:#176b7b}}code{{overflow-wrap:anywhere}}</style>
<h1>M2：总体PET指标提供了多少分类信息？</h1><p>2026-11-06 · ADNI4 FBP队列 · 同一293人（CN190、MCI103）· 已完成内部五折验证与两项匹配敏感性分析</p>
<div class="lead"><b>当前总体PET指标提供了超出人口学的区分信息，但本次表现低于四项血液模型。</b><br>M0 AUC {m['M0']['roc_auc']:.3f} → M2 AUC <b>{m['M2']['roc_auc']:.3f}</b>，增量{ci0.delta:+.3f}，配对条件区间{ci0.conditional_ci_low:+.3f}至{ci0.conditional_ci_high:+.3f}。M1血液模型AUC为{m['M1']['roc_auc']:.3f}；M2−M1为{ci1.delta:+.3f}，条件区间{ci1.conditional_ci_low:+.3f}至{ci1.conditional_ci_high:+.3f}。这些比较衡量预测区分能力，不是“解释了多少疾病原因”或信息量百分比。</div>
<h2>1. 完全沿用的比较条件</h2><p>M0：年龄、性别、教育；M1：M0＋p-tau217、Aβ42/40、NfL、GFAP；M2：M0＋一个总体PET指标SUMMARY_SUVR。M2没有血液输入，也不是不含人口学的纯SUVR模型。它尚未使用原始影像、脑区分布或CNN。</p>
<p>M2按事先方案使用已按全小脑归一化的总体SUVR，没有重复归一化，也没有加入等价Centiloid或PET阳性标签。原始定量表的RID、扫描日期、LONIUID、FBP示踪剂、qc_flag=2、SUVR及参考区值逐项核对通过。</p>
<p>使用原有五个外层患者划分，内层三折名单也与M0/M1一致。年龄、教育和原始SUVR仅在训练部分标准化；性别保留0/1。L2逻辑回归以内层AUC从C=0.1、1、10选择；无插补、极端值删除、类别重加权或阈值调节。阈值固定0.5。M0/M1沿用保存的折外预测，已用对应保存模型复现，原指标和bootstrap区间也已复现。</p>
<h2>2. 三模型的实际结果</h2>{tbl(pd.DataFrame(rows))}
<p>AUC不是准确率：M2的0.687描述排序区分能力；阈值0.5时准确率为{pct(m['M2']['accuracy'])}。类别不平衡下，全猜CN也有64.8%准确率，因此同时报告平衡准确率与两类识别率。Brier误差低于M0、高于M1，提示概率预测误差同样介于二者之间；这不等于已经充分校准。</p>
<img src="M0_M1_M2_evaluation.png" alt="三模型ROC、各折AUC、M2混淆矩阵、AUC差值区间、PET分布及校准">
<h2>3. 用人数解释效果</h2><table><tr><th>模型</th><th>103名MCI中识别出</th><th>漏掉MCI</th><th>190名CN中误报为MCI</th></tr>
<tr><td>M0 人口学</td><td>10</td><td>93</td><td>12</td></tr><tr><td>M1 人口学＋血液</td><td>53</td><td>50</td><td>22</td></tr><tr><td>M2 人口学＋PET</td><td>38</td><td>65</td><td>20</td></tr></table>
<p>相对M0，M2净多识别28名MCI，同时净增加8名CN误报；相对M1，M2净少识别15名MCI、少2名CN误报。这是在同一0.5阈值下的结果，不能将阈值相关的数字当成所有使用条件下的固定性能。</p>
<p>逐人看，M2纠正了M1的15个错误（13名CN、2名MCI），也将M1原本正确的28人判错（11名CN、17名MCI）；两者共同判错{bothwrong}人。说明两者预测不完全相同，<b>但存在不同错误不保证融合能够学习出增益</b>，仍需M3直接验证。</p>
<h2>4. PET信号的含义与局限</h2>{tbl(desc)}
<p>CN的SUVR中位数为1.025，MCI为1.188；两组分布明显重叠。SUVR在五折模型中的系数均为正，约{petcoef.coefficient.min():.3f}–{petcoef.coefficient.max():.3f}（每个训练集标准差），支持它在当前模型中具有一致方向的条件关联。这不是因果效应或显著性检验，也不能解释为单凭SUVR即可确定某人的临床状态。</p>
<p>这里的目标是CN/MCI临床分组，PET指标反映总体Aβ相关摄取，两者并不等价。M2只压缩为一个总体数值，M1有四项血液变量；当前结果不能推广为“血液在所有方面优于PET”，也没有检验区域影像或CNN能否提供更多信息。若比较空间图像模型，必须在同一可用影像患者集合上重跑对照。</p>
<h2>5. 结果在各折和敏感性分析中的表现</h2>{tbl(folds)}
<p>M2在{fold_count}/5个外层折高于M0，第5折略低；五折均低于M1。外层折训练样本相互重叠，五折不是五项独立研究。</p>{tbl(sens_table)}
<p>两项敏感性分析分别沿用之前已经在对应子集中重新训练的M0/M1，再在完全相同的患者与内外层划分上训练M2，没有把子集与全队列结果直接比较。</p>
<p>排除Batch 3后，M2 AUC约0.707，仍高于M0；M2−M1的区间跨0，此子集不能清楚区分两者。收紧两端诊断一致性后，M2约0.684，仍高于M0且低于M1。总体上，PET相对人口学的增益较一致，但血液与PET的差距仍受样本构成影响。</p>
<h2>6. 不确定性与下一步</h2><p class="note">2000次bootstrap对同一患者的三模型固定折外预测同时重采样，并保持CN/MCI数量。区间仅条件于本次划分和已训练模型；没有每次重新训练，未涵盖完整训练变异、模型选择或站点聚集不确定性。当前仍无外部/站点独立验证，队列是有FBP配对且资料完整的ADNI4参与者。</p>
<p><b>本次可回答：</b>总体PET数值在人口学基础上增加了约0.086 AUC的内部区分能力；当前M2弱于M1，且仍漏掉65/103名MCI。<b>本次不能回答：</b>PET能否在血液基础上继续增加信息。下一步应按预定方案运行M3（人口学＋四项血液＋SUMMARY_SUVR），重点比较M3−M1；不要因M2分数较低就提前放弃PET，也不要因错误不同就提前宣称融合有效。</p>
<h2>7. 保存和复现</h2><p>已保存参数与源文件校验值、五折模型、调参记录、标准化检查、系数、逐患者预测、两项敏感性分析、图表及验证记录。原始数据和M0/M1结果未改写。</p>
<p><a href="model_metrics.csv">三模型性能与区间</a> · <a href="paired_differences.csv">成对差值与区间</a> · <a href="paired_fold_auc.csv">各折AUC</a> · <a href="sensitivity_summary.csv">敏感性分析</a> · <a href="pet_descriptives.csv">PET描述统计</a> · <a href="M0_M1_M2_evaluation.pdf">比较图PDF</a> · <a href="validation_checks.json">验证记录</a></p>
<p>患者级结果及模型保存在restricted子目录。PET特征定义依据本地ADNI_UCBerkeley_AmyloidPET_Methods_v3_2025-06-30.pdf；所有结果来自本次真实运行，未训练M3或图像网络。</p></html>'''
(OUT/'M2_Report.html').write_text(html,encoding='utf-8')
versions=json.loads((OUT/'runtime_versions.json').read_text());versions['matplotlib']=matplotlib.__version__
(OUT/'runtime_versions.json').write_text(json.dumps(versions,indent=2))
(OUT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items() if k!='python')+'\n')
(OUT/'REPRODUCE.txt').write_text('Run from the original project workspace. Keep M0/M1 and FBP_ADNI4_Project_v01 outputs available.\npython scripts/run_m2.py\npython scripts/report_m2.py\n\nInput data remain subject to ADNI access conditions. No synthetic data or external validation.\n')
shutil.copy2(__file__,OUT/'report_m2.py')
print(json.dumps({'report':str(OUT/'M2_Report.html'),'M2_confusion_matrix':cm.tolist(),'M1_M2_both_wrong':bothwrong,
                  'M2_vs_M0_positive_folds':fold_count},ensure_ascii=False))
