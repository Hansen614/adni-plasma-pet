"""Aggregate report and plots for the prespecified four-region follow-up."""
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

OUT=Path('outputs/Regional_PET_LR_v01')
r=json.loads((OUT/'regional_results.json').read_text());primary=r['primary'];m=primary['metrics']
est=pd.read_csv(OUT/'model_metrics.csv');delta=pd.read_csv(OUT/'paired_differences.csv')
folds=pd.read_csv(OUT/'paired_fold_auc.csv');sens=pd.read_csv(OUT/'sensitivity_summary.csv')
p=pd.read_csv(OUT/'restricted/paired_oof_predictions.csv');y=p.target_mci.to_numpy()
coef=pd.read_csv(OUT/'coefficient_stability.csv');trans=pd.read_csv(OUT/'prediction_transitions.csv')
correlations=pd.read_csv(OUT/'regional_correlations.csv').set_index('feature')
auc=delta[delta.metric.eq('roc_auc')].set_index('comparison')
colors={'M1':'#117c83','M2':'#bc7025','M3':'#a23c7d','M2R':'#9d8c20','M3R':'#3956a4'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,axs=plt.subplots(2,3,figsize=(15,8.5),layout='constrained')
for name in ['M1','M2','M3','M2R','M3R']:
    fpr,tpr,_=roc_curve(y,p['p_MCI_'+name])
    axs[0,0].plot(fpr,tpr,lw=2 if name=='M3R' else 1.4,color=colors[name],
                  ls='--' if name.endswith('R') else '-',label=f'{name}: {m[name]["roc_auc"]:.3f}')
axs[0,0].plot([0,1],[0,1],'--',color='#aaa',lw=1)
axs[0,0].set(title='A. ROC: same held-out patients',xlabel='False positive rate',ylabel='MCI sensitivity',xlim=(0,1),ylim=(0,1))
axs[0,0].legend(loc='lower right')
axs[0,1].bar(folds.fold-.17,folds.M3R_minus_M3,width=.34,color=colors['M3'],label='M3R minus M3')
axs[0,1].bar(folds.fold+.17,folds.M3R_minus_M1,width=.34,color=colors['M1'],label='M3R minus M1')
axs[0,1].axhline(0,color='#888',lw=1)
axs[0,1].set(title='B. Regional fusion: fold-level changes',xlabel='Fixed outer fold',ylabel='AUC difference',xticks=range(1,6),ylim=(-.045,.075));axs[0,1].legend()
cm=np.array(primary['confusion_matrices']['M3R'])
axs[0,2].imshow(cm,cmap='Blues',vmin=0,vmax=190)
for i in range(2):
    for j in range(2):axs[0,2].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=25,color='white' if cm[i,j]>95 else '#243540')
axs[0,2].set(title='C. M3R confusion matrix',xlabel='Predicted at threshold 0.5',ylabel='Actual',xticks=[0,1],xticklabels=['CN','MCI'],yticks=[0,1],yticklabels=['CN','MCI'])
comparisons=['M3R_minus_M3','M3R_minus_M1','M2R_minus_M2']
for j,name in enumerate(comparisons):
    v=auc.loc[name]
    axs[1,0].errorbar(v.delta,j,xerr=[[v.delta-v.conditional_ci_low],[v.conditional_ci_high-v.delta]],fmt='o',capsize=5,color=colors['M3R'],lw=2)
axs[1,0].axvline(0,ls='--',color='#999')
axs[1,0].set(yticks=range(3),yticklabels=['M3R minus M3','M3R minus M1','M2R minus M2'],ylim=(-.6,2.6),
    title='D. Paired AUC differences',xlabel='Difference; conditional 95% bootstrap interval')
im=axs[1,1].imshow(correlations.to_numpy(),vmin=.9,vmax=1,cmap='YlGnBu')
for i in range(4):
    for j in range(4):
        val=correlations.iloc[i,j]
        axs[1,1].text(j,i,f'{val:.2f}',ha='center',va='center',color='white' if val>.96 else '#243540')
labs=['Frontal','Cingulate','Parietal','Temporal']
axs[1,1].set(title='E. Regional predictor correlations',xticks=range(4),xticklabels=labs,yticks=range(4),yticklabels=labs)
axs[1,1].tick_params(axis='x',labelrotation=30)
v=auc.loc['M3R_minus_M1']
rows=[('Primary: n=293',v.delta,v.conditional_ci_low,v.conditional_ci_high)]
for label,name in [('Exclude Batch3: n=212','exclude_batch3'),('Concordant diagnoses: n=285','both_diagnoses_90d')]:
    v=sens[sens.analysis.eq(name)].iloc[0]
    rows.append((label,v.M3R_minus_M1_delta,v.M3R_minus_M1_low,v.M3R_minus_M1_high))
for j,(label,value,low,high) in enumerate(rows):
    axs[1,2].errorbar(value,j,xerr=[[value-low],[high-value]],fmt='o',capsize=4,color=colors['M3R'])
axs[1,2].axvline(0,ls='--',color='#999')
axs[1,2].set(title='F. Regional fusion versus blood',yticks=range(3),yticklabels=[x[0] for x in rows],ylim=(-.5,2.5),xlabel='AUC difference; conditional 95% interval')
fig.suptitle('Four-region PET follow-up: small AUC increases, uncertain incremental benefit | n=293',fontsize=14)
fig.savefig(OUT/'Regional_PET_evaluation.png',dpi=180);fig.savefig(OUT/'Regional_PET_evaluation.pdf');plt.close(fig)

def tbl(d):return d.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}')
def pct(v):return f'{100*v:.1f}%'
labels={'roc_auc':'ROC AUC','accuracy':'准确率','balanced_accuracy':'平衡准确率','sensitivity_MCI':'MCI敏感度',
        'specificity_CN':'CN特异度','average_precision':'平均精确率AP','brier_score':'Brier误差↓','log_loss':'对数损失↓'}
metric_rows=[]
for field,label in labels.items():
    fmt=pct if field in ['accuracy','balanced_accuracy','sensitivity_MCI','specificity_CN'] else lambda x:f'{x:.4f}'
    metric_rows.append({'指标':label,**{n:fmt(m[n][field]) for n in ['M1','M2','M3','M2R','M3R']}})
contrast_table=auc.reset_index()[['comparison','delta','conditional_ci_low','conditional_ci_high']]
contrast_table.columns=['比较','AUC差值','条件95%下限','条件95%上限']
sens_table=sens[['analysis','n','M1_auc','M3_auc','M3R_auc','M3R_minus_M3_delta','M3R_minus_M1_delta','M3R_minus_M1_low','M3R_minus_M1_high']].copy()
sens_table.analysis=sens_table.analysis.map({'exclude_batch3':'排除Batch3','both_diagnoses_90d':'两端诊断90天内一致'})
sens_table.columns=['分析','人数','M1 AUC','M3 AUC','M3R AUC','M3R−M3','M3R−M1','后者区间下限','后者区间上限']
region_coef=coef[coef.model.eq('M3R')&coef.feature.str.startswith('PET_')].copy()
ci=auc.loc['M3R_minus_M3'];ci1=auc.loc['M3R_minus_M1'];ci2=auc.loc['M2R_minus_M2']
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四脑区PET逻辑回归补充实验</title><style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#243540;line-height:1.8}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}}td,th{{padding:9px;border-bottom:1px solid #dde4e8;text-align:left}}th{{background:#edf1f8}}.lead{{background:#edf1f8;padding:20px;border-left:5px solid #3956a4}}.note{{background:#fff3df;padding:18px}}img{{max-width:100%;height:auto}}a{{color:#176b7b}}code{{overflow-wrap:anywhere}}</style>
<h1>总体PET改成四脑区，融合是否改善？</h1><p>2026-11-06 · 探索性补充 · 同一293人（CN190、MCI103）· 已完成M2R、M3R及两项敏感性分析</p>
<div class="lead"><b>脑区表示带来了小幅AUC上升，但目前没有明确证据表明它改善了血液模型。</b><br>区域融合M3R AUC为{m['M3R']['roc_auc']:.4f}；相对总体融合M3的增量为{ci.delta:+.4f}，条件95%区间{ci.conditional_ci_low:+.4f}至{ci.conditional_ci_high:+.4f}。相对血液M1仅增加{ci1.delta:+.4f}，区间{ci1.conditional_ci_low:+.4f}至{ci1.conditional_ci_high:+.4f}。三个预定AUC比较的区间均跨0，不能宣称可靠提升。固定阈值下的分类率并未同步改善。</div>
<h2>1. 固定的实验设计</h2><p>仅使用Berkeley方法附录1定义的四组皮层子区：额叶9个双侧子区、前/后扣带4个、顶叶4个、外侧颞叶3个。按子区体积加权生成四个SUVR；体积只作权重，不作为预测变量。总体SUVR由这四个特征替换，不重复添加。子区总体积与原SUMMARY_VOLUME一致，重建总体SUVR的最大误差约0.00067，符合表中数值舍入产生的误差范围。293人均有完整正值且处理质控为2，没有新增下载或排除参与者。</p>
<p>M2R：人口学＋四脑区，共7变量；M3R：人口学＋四项血液＋四脑区，共11变量。沿用既有五折患者划分及内层三折名单、L2逻辑回归、C=0.1/1/10、训练折内标准化、血液log2、固定0.5阈值；无新增插补、极端值删除、脑区筛选或阈值搜索。原M1/M2/M3的保存模型、预测和区间均复现，原结果文件未改变。</p>
<h2>2. 实际模型结果</h2>{tbl(pd.DataFrame(metric_rows))}
<p>M1=人口学＋血液，M2=人口学＋总体PET，M3=人口学＋血液＋总体PET；字母R表示用四脑区替换总体PET。所有数字均来自相同患者的折外预测。</p>
{tbl(contrast_table)}
<img src="Regional_PET_evaluation.png" alt="模型ROC、各折增量、区域融合混淆矩阵、配对区间、区域相关性及敏感性结果">
<h2>3. AUC略升，为什么实际分类反而略差？</h2><p>AUC衡量跨阈值的预测排序，准确率与敏感度则依赖固定0.5阈值，二者不必同向变化。M3R正确识别52/103名MCI，漏掉51名；正确识别166/190名CN，误报24名。M1和M3均识别53名MCI、误报22名CN，因此M3R净少识别1名MCI，并多误报2名CN。其准确率74.4%，低于M1/M3的75.4%；平衡准确率68.9%，也低于69.9%。</p>
<p>逐人看，相对M1，M3R纠正5人的原有错误，同时把8名原本正确者判错；相对M3，纠正4人、引入7个新错误。平均精确率未提高，Brier误差也未优于M1。不能因为AUC点估计最高，就把区域融合称为整体最好的模型。</p>{tbl(trans)}
<h2>4. 小幅变化是否稳定？</h2>{tbl(folds)}
<p>M3R在4/5个折高于M3和M1，但第2折均下降约0.033；4个正向折并不等于4次独立重复验证，因为外层训练集有重叠。主AUC使用全部折外预测计算，不等于五个AUC的简单平均。</p>{tbl(sens_table)}
<p>排除Batch3后，M3R相对M1仅增加约0.0011；两端诊断一致时增加约0.0100。两种情况下，与M1或M3的差值区间均跨0。区域PET单模态相对总体PET也仅小幅上升，区间跨0。敏感性模型均在对应子集中重新训练，且与已在相同子集训练的参照模型比较。</p>
<h2>5. 区域系数能告诉我们什么？</h2><p>四区域相关系数约0.928–0.974，信息高度相关。M3R中顶叶系数五折均为正、额叶五折均为负，其他区域符号或幅度也有波动；这是控制其他相关变量后、受正则化影响的条件权重，<b>不能把负系数解释成某脑区摄取有保护作用，也不能把权重大小当作病理重要性排名</b>。</p>{tbl(region_coef)}
<p>当前结果与“粗略区域表示可能提供少量额外排序信息”相容，但还不足以排除抽样和训练变异，也无法区分区域分布与总体负担重新加权的贡献。它不证明CNN一定会更好。</p>
<h2>6. 可信范围与复核</h2><p class="note">本补充是在看到M3结果后设计的，虽在区域模型拟合前固定了特征与对照，仍属于探索性分析；同一队列的反复分析不等于全新独立验证。2000次bootstrap对同一患者各模型的固定折外预测共同重采样，区间仅条件于当前预测；未包含全流程重训、站点聚集或研究方案选择带来的不确定性，也没有多重比较校正。无外部或站点独立验证。</p>
<p>两套模型均通过源数据重建、患者/标签/内外层名单核对、训练集标准化和模型重载检查。另用不依赖原Pipeline/GridSearchCV的数组实现，独立重做主分析的内层调参与外层拟合；十个模型的C选择一致，全部预测最大差约2.22×10⁻¹⁶，AUC和混淆矩阵复现。</p>
<h2>7. 项目下一步</h2><p>这次有边界的区域逻辑回归补充已完成。保留M1、M3和M3R作为参照，停止围绕当前区域组合继续试配方。接下来按既定主线准备M5：先核对FBP影像可用性与预处理，再检验图像表示能否提供粗粒度区域表没有提供的预测价值。若影像可用人数改变，需在相同影像子集重跑这些基线。</p>
<h2>8. 交付文件</h2><p><a href="model_metrics.csv">五模型指标与区间</a> · <a href="paired_differences.csv">预定配对比较</a> · <a href="sensitivity_summary.csv">敏感性分析</a> · <a href="roi_definitions.csv">脑区定义</a> · <a href="Regional_PET_evaluation.pdf">比较图PDF</a> · <a href="independent_verification.json">独立复核</a></p>
<p>M2R/M3R子目录保存五折模型、调参和标准化记录；restricted保存患者级建模表及折外预测；sensitivity保存两项匹配子集分析。未训练图像CNN，未改写原始数据或此前M1/M2/M3结果。</p></html>'''
(OUT/'Regional_PET_Report.html').write_text(html,encoding='utf-8')
versions=json.loads((OUT/'runtime_versions.json').read_text());versions['matplotlib']=matplotlib.__version__
(OUT/'runtime_versions.json').write_text(json.dumps(versions,indent=2))
(OUT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items() if k!='python')+'\n')
(OUT/'REPRODUCE.txt').write_text('Run from original workspace with previous FBP_ADNI4_Project_v01 and M1/M2/M3 results available.\npython scripts/prepare_regional_pet.py\npython scripts/run_regional_pet.py\npython scripts/verify_regional_pet.py\npython scripts/report_regional_pet.py\n\nRegion mapping is fixed in regional_analysis_plan.json before model fitting. Patient files remain local.\n')
shutil.copy2(__file__,OUT/'report_regional_pet.py')
print(json.dumps({'report':str(OUT/'Regional_PET_Report.html'),'M2R_auc':m['M2R']['roc_auc'],
                  'M3R_auc':m['M3R']['roc_auc'],'M3R_confusion_matrix':cm.tolist()},ensure_ascii=False))
