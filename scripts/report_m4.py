"""Read completed fits, independently verify checkpoints, and report actual results."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix,roc_auc_score
from run_m4 import BloodMLP,transform,predict,BLOOD,DEMO,CONT,SEED,metrics,sha

OUT=Path('outputs/M4_Blood_MLP_v01')
assert (OUT/'run_complete.json').exists()
config=json.loads((OUT/'run_config.json').read_text())
assert config['source_sha256']['script']==sha(Path(__file__).with_name('run_m4.py'))
assert config['source_sha256']['baseline_code']==sha(Path(__file__).with_name('run_m1.py'))
verified=[]
for folder in [OUT]+sorted((OUT/'sensitivity').iterdir()):
    d=pd.read_csv(folder/'restricted/input_snapshot.csv')
    oof=pd.read_csv(folder/'restricted/oof_predictions.csv')
    seeds=pd.read_csv(folder/'restricted/M4_all_seed_predictions.csv')
    assert d.RID.is_unique and d.RID.equals(oof.RID) and d.RID.equals(seeds.RID)
    assert d[['target_mci','outer_fold']].equals(oof[['target_mci','outer_fold']])
    for path in (folder/'M4/restricted').glob('*.pt'):
        info=json.loads(path.with_suffix('.json').read_text());f=info['outer_fold'];s=info['seed_series']
        tr=d[d.outer_fold.ne(f)];te=d[d.outer_fold.eq(f)];p=info['preprocessor']
        assert set(info['training_RIDs'])==set(tr.RID) and set(info['test_RIDs'])==set(te.RID)
        assert set(info['training_RIDs']).isdisjoint(info['test_RIDs'])
        assert p['fit_RIDs']==tr.RID.tolist()
        np.testing.assert_allclose(p['blood_mean'],np.log2(tr[BLOOD]).mean())
        np.testing.assert_allclose(p['blood_scale'],np.log2(tr[BLOOD]).std(ddof=0))
        np.testing.assert_allclose(p['demo_mean'],tr[CONT].mean())
        np.testing.assert_allclose(p['demo_scale'],tr[CONT].std(ddof=0))
        model=BloodMLP();model.load_state_dict(torch.load(path,weights_only=True))
        pred=predict(model,transform(te,p))
        np.testing.assert_allclose(pred,seeds.loc[d.outer_fold.eq(f),f'p_M4_seed_{s}'],atol=1e-7)
        verified.append({'analysis':folder.name,'fold':f,'seed':s,'checkpoint_and_scaler_verified':True})
    for m in ['M0','M1','M4']:
        y=oof.target_mci.to_numpy();p=oof['p_'+m].to_numpy()
        a=p[y==1];b=p[y==0]
        auc=((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b))
        assert np.isclose(auc,roc_auc_score(y,p))
        saved=pd.read_csv(folder/'model_metrics.csv').set_index('model').loc[m]
        for name,value in metrics(y,p).items():assert np.isclose(value,saved[name])
pd.DataFrame(verified).to_csv(OUT/'independent_verification.csv',index=False)

data=pd.read_csv(OUT/'restricted/oof_predictions.csv')
met=pd.read_csv(OUT/'model_metrics.csv').set_index('model')
paired=pd.read_csv(OUT/'paired_comparisons.csv')
seedmet=pd.read_csv(OUT/'M4_seed_metrics.csv')
fold4=pd.read_csv(OUT/'M4/M4_fold_metrics.csv');primaryfold=fold4[fold4.seed.eq(SEED)]
hist=pd.read_csv(OUT/'M4/training_history.csv')
tuning=pd.read_csv(OUT/'M4/inner_cv_tuning.csv')
selected=pd.read_csv(OUT/'M4/selected_configs.csv')
sens=pd.read_csv(OUT/'sensitivity_summary.csv')
y=data.target_mci.to_numpy()
colors={'M0':'#758594','M1':'#237D9B','M4':'#C87925'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
for m in ['M0','M1','M4']:
    p=data['p_'+m].to_numpy();fpr,tpr,_=roc_curve(y,p);pr,re,_=precision_recall_curve(y,p)
    axes[0].plot(fpr,tpr,label=f'{m}: AUC {met.loc[m,"roc_auc"]:.3f}',color=colors[m])
    axes[1].plot(re,pr,label=f'{m}: AP {met.loc[m,"average_precision"]:.3f}',color=colors[m])
    bins=pd.qcut(p,5,duplicates='drop')
    cal=pd.DataFrame({'p':p,'y':y,'bin':bins}).groupby('bin',observed=True).agg(p=('p','mean'),y=('y','mean'),n=('y','size'))
    axes[2].plot(cal.p,cal.y,'o-',label=m,color=colors[m])
axes[0].plot([0,1],[0,1],'--',color='#bbb');axes[1].axhline(y.mean(),ls='--',color='#bbb')
axes[2].plot([0,1],[0,1],'--',color='#bbb')
for ax,title,xlab,ylab in zip(axes,['ROC','Precision-recall','Calibration: 5 equal-count bins'],
                            ['False positive rate','Recall (MCI)','Mean predicted MCI probability'],
                            ['True positive rate','Precision (MCI)','Observed MCI fraction']):
    ax.set(title=title,xlabel=xlab,ylabel=ylab,xlim=(0,1),ylim=(0,1));ax.legend(frameon=False,fontsize=9)
fig.suptitle('Fixed 5-fold out-of-fold predictions | 293 participants | M4 prespecified primary seed')
fig.savefig(OUT/'model_comparison.png',dpi=180);fig.savefig(OUT/'model_comparison.pdf');plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(10.5,3.4),layout='constrained')
cms={}
for ax,m in zip(axes,['M0','M1','M4']):
    cm=confusion_matrix(y,data['p_'+m].ge(.5),labels=[0,1]);cms[m]=cm.tolist()
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=190)
    for (i,j),value in np.ndenumerate(cm):ax.text(j,i,str(value),ha='center',va='center',color='white' if value>100 else '#222',fontsize=16)
    ax.set(xticks=[0,1],xticklabels=['CN','MCI'],yticks=[0,1],yticklabels=['CN','MCI'],xlabel='Predicted',ylabel='Actual',title=m)
fig.suptitle('Confusion matrices | fixed probability threshold 0.5')
fig.savefig(OUT/'confusion_matrices.png',dpi=180);fig.savefig(OUT/'confusion_matrices.pdf');plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
for ax,choice in zip(axes.flat[:5],selected.to_dict('records')):
    f=choice['outer_fold'];c=choice['config_id']
    h=hist[hist.stage.eq('inner') & hist.outer_fold.eq(f) & hist.config_id.eq(c) & hist.inner_fold.eq(1)]
    best=tuning[tuning.outer_fold.eq(f)&tuning.config_id.eq(c)&tuning.inner_fold.eq(1)].iloc[0].best_epoch
    ax.plot(h.epoch,h.train_loss,label='Training',color=colors['M1'])
    ax.plot(h.epoch,h.validation_loss,label='Inner validation',color=colors['M4'])
    ax.axvline(best,ls=':',color='#555');ax.set(title=f'Outer fold {f} / inner fold 1',xlabel='Epoch',ylabel='BCE loss');ax.legend(frameon=False,fontsize=8)
axes[1,2].bar(seedmet.seed.astype(str),seedmet.roc_auc,color=[colors['M4'],'#91B7C6','#91B7C6'])
axes[1,2].axhline(met.loc['M1','roc_auc'],ls='--',color=colors['M1'],label='M1 AUC')
axes[1,2].set(title='Seed sensitivity (fixed settings)',ylabel='Pooled OOF AUC',ylim=(0,1));axes[1,2].tick_params(axis='x',rotation=20);axes[1,2].legend(frameon=False,fontsize=8)
fig.suptitle('Selected-configuration training diagnostics | Inner validation only')
fig.savefig(OUT/'training_diagnostics.png',dpi=180);fig.savefig(OUT/'training_diagnostics.pdf');plt.close(fig)

def table(d):return d.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')
display=[]
for m in ['M0','M1','M4']:
    z=met.loc[m]
    display.append({'模型':m,'AUC（条件95%区间）':f'{z.roc_auc:.3f} [{z.roc_auc_ci_low:.3f}, {z.roc_auc_ci_high:.3f}]',
        '平衡准确率':z.balanced_accuracy,'MCI敏感度':z.sensitivity_MCI,'CN特异度':z.specificity_CN,
        '平均精确率AP':z.average_precision,'Brier误差↓':z.brier_score})
delta=paired[paired.comparison.eq('M4 minus M1')&paired.metric.eq('roc_auc')].iloc[0]
delta10=paired[paired.comparison.eq('M1 minus M0')&paired.metric.eq('roc_auc')].iloc[0]
if delta.conditional_ci_low>0:
    conclusion='本次固定交叉验证结果支持M4相对M1有增益；仍需结合种子和敏感性分析判断稳定性。'
elif delta.conditional_ci_high<0:
    conclusion='本次固定交叉验证中M4低于M1，条件区间也位于零以下；当前小型网络没有优于逻辑回归。'
else:
    conclusion='M4与M1的AUC差值区间包含零，目前没有清楚证据表明小型MLP优于逻辑回归；这不等于已证明二者等效。'
sens_display=sens[['analysis','n','model','roc_auc','balanced_accuracy','sensitivity_MCI','specificity_CN']].copy()
seedcols=seedmet[['seed','roc_auc','balanced_accuracy','sensitivity_MCI','specificity_CN']]
folds=primaryfold[['fold','learning_rate','weight_decay','refit_epochs','train_auc_apparent','roc_auc']].copy()
correct={m:data['p_'+m].ge(.5).to_numpy()==y for m in ['M0','M1','M4']}
rescued=int((~correct['M1']&correct['M4']).sum());lost=int((correct['M1']&~correct['M4']).sum())
cap_count=int(tuning.stopped_epoch.eq(200).sum())
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>M4血液MLP与M0/M1对照</title>
<style>body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;line-height:1.75;color:#243540}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px;border-bottom:1px solid #dbe3e8;text-align:left}}th{{background:#eef5f7}}img{{max-width:100%}}.lead{{padding:18px 22px;background:#eaf4f6;border-left:5px solid #237D9B}}.note{{padding:16px;background:#fff3df}}code{{overflow-wrap:anywhere}}a{{color:#17678a}}</style>
<h1>M4：小型血液MLP与M0、M1的实际训练结果</h1><p>2026-11-06 · ADNI4 / FBP配对完整资料队列 · 293人（CN190，MCI103）</p>
<div class="lead"><b>已完成真实训练和验证。</b>M0人口学逻辑回归AUC={met.loc['M0','roc_auc']:.3f}；M1血液＋人口学逻辑回归={met.loc['M1','roc_auc']:.3f}；M4血液MLP＋人口学={met.loc['M4','roc_auc']:.3f}。<br>{conclusion}</div>
<h2>1. 实际做了什么</h2><p>三模型使用完全相同的293人、同一固定患者级五折划分、同一内层三折划分。M0输入年龄/性别/教育；M1与M4增加四项Fujirebio血液指标（p-tau217、Aβ42/40、NfL、GFAP）。M4没有读取任何PET、访视、批次、患者标识或诊断量表作为预测输入。</p>
<p>M4血液编码器为4→16→8，拼接3项人口学后用11→8→1分类头，共321个参数。隐藏层ReLU，Dropout=0.1，AdamW，无类别加权。四项血液log2后标准化，年龄/教育标准化，性别0/1；所有标准化只在相应训练部分拟合。M0/M1在本次目录重新拟合，其预测与此前结果核对一致。</p>
<p>内层只比较学习率0.001/0.0003与权重衰减0.0001/0.001的4种组合，最多200轮，验证BCE连续20轮无改善停止。每个内层保留最佳BCE的检查点，按内层平均AUC选择配置；外层用所选配置三个最佳轮数的中位数在全部外层训练患者上重训。外层评价患者不参与停止、标准化或调参。共有{cap_count}/60个主分析内层训练运行至200轮上限；这是预定预算，未因外层成绩改变。</p>
<h2>2. 同一批患者上的公平比较</h2>{table(pd.DataFrame(display))}
<p>M1相对M0的AUC差值为{delta10.difference:+.3f}，条件95%区间[{delta10.conditional_ci_low:.3f}, {delta10.conditional_ci_high:.3f}]。M4相对M1为<b>{delta.difference:+.3f}</b>，区间[{delta.conditional_ci_low:.3f}, {delta.conditional_ci_high:.3f}]。差值直接使用同一批患者的配对重采样计算，不能用两个独立区间是否重叠代替差值分析。</p>
<p class="note">AUC衡量排序区分能力，不等于准确率。所有敏感度、特异度和平衡准确率采用事先固定的0.5阈值。2000次按真实类别分层的患者级bootstrap仅对固定的验证预测进行重采样，区间不覆盖重新划分、重新训练与模型选择的全部不确定性；本结果不是外部验证或临床部署证据。</p>
<img src="model_comparison.png" alt="三模型ROC、精确率召回率及校准曲线">
<h2>3. 具体哪些错误发生了变化</h2><p>混淆矩阵行表示实际分组，列表示预测分组。M4识别出{cms['M4'][1][1]}/103名MCI，漏掉{cms['M4'][1][0]}名；把{cms['M4'][0][1]}/190名CN判为MCI。相对M1，M4纠正了{rescued}人的错误，同时新增{lost}人的错误。此处是固定阈值下的个体分类变化，不代表临床效益。</p><img src="confusion_matrices.png" alt="固定阈值混淆矩阵">
<h2>4. 五折表现、训练曲线与随机性</h2>{table(folds)}
<p>train_auc_apparent来自参与训练的患者，只用于观察过拟合，不能作为模型性能。roc_auc来自该折未参与训练的患者。三次随机种子复跑保持同一内层选定配置和训练轮数，仅改变外层初始化、批次顺序与Dropout；报告全部结果，主结果固定为种子系列20261106，并非三次中的最佳值。</p>{table(seedcols)}
<img src="training_diagnostics.png" alt="内层训练曲线与三种子结果"><p>上图每个外层轮次展示所选配置的第一个内层训练/验证曲线；完整三个内层和全部配置的逐轮日志均已保留。虚线标记该内层选择的最佳轮数。没有用外层评价集绘制逐轮选模曲线。</p>
<h2>5. 三项敏感性检查</h2>{table(sens_display)}
<p>180d：血液与PET相隔≤180天；exclude_batch3：排除带Batch3备注者；both_diagnoses_90d：血液与PET两端附近90天诊断均一致。每种条件下重新拟合并在训练部分重新调参M0、M1、M4，沿用原外层折号；M4使用主种子，不把这些结果当作额外独立队列。各子目录保留对应差值区间。筛选条件变化也会改变人群组成，因此性能变化不能直接归因于批次或时间间隔的因果效应。</p>
<h2>6. 对项目的意义</h2><p>本阶段回答“血液信息有多少价值，以及小型非线性模型是否比线性模型更好”。即使MLP没有超越M1，它仍提供了可复用的血液分支和后续M6的同结构消融对照。后续融合是否有益，必须由同一影像可用患者集合上的M4/M5/M6比较回答，不能从本次结果预先推断。</p>
<p>保存的是各训练折内的血液编码器及分类头。将来M6可以重训相同编码器，或仅从对应训练折的M4权重初始化；不能用全体患者标签训练编码器后再做交叉验证。不同折的8维隐特征坐标也不保证相同，不能拼成一张表后直接当作统一生物学表征解释。</p>
<h2>7. 核验、文件和局限</h2><p>已核对输入与原血液源行、原固定划分、三模型内层分割一致性、训练集标准化统计、梯度有限性、同种子精确复现、独立NumPy前向计算、全部30个外层MLP检查点重新加载预测，以及手工秩比较AUC。三项敏感性分析均重新训练全部模型。当前未完成站点独立验证和REGISTRY优先日期口径重训；没有外部测试，且完整资料筛选与影像可用性仍会影响推广范围。</p>
<p>没有自动删除离群值、没有插补、没有按外层成绩选择模型或阈值。尚未训练最终全293人部署模型，也没有将本次结果解释为AD病理确诊或未来转归预测。</p>
<p><a href="model_metrics.csv">主结果表</a> · <a href="paired_comparisons.csv">配对差值与条件区间</a> · <a href="M4_seed_metrics.csv">全部种子结果</a> · <a href="sensitivity_summary.csv">敏感性结果</a> · <a href="independent_verification.csv">独立核验记录</a>。患者级预测、名单和模型权重位于本地restricted子目录。</p>
<p>方法参考：<a href="https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html">PyTorch二分类损失</a>；<a href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html">嵌套交叉验证</a>。数据与数值来自本次本地真实运行。</p></html>'''
(OUT/'M4_Report.html').write_text(html,encoding='utf-8')
shutil.copy2(Path(__file__),OUT/'report_m4.py')
result={'primary_auc':met.roc_auc.to_dict(),'delta_M4_minus_M1':delta.to_dict(),
        'delta_M1_minus_M0':delta10.to_dict(),'confusion_matrices':cms,'seed_auc':seedmet[['seed','roc_auc']].to_dict('records'),
        'primary_fold_auc':primaryfold[['fold','roc_auc','train_auc_apparent']].to_dict('records'),
        'verified_checkpoint_count':len(verified),'report':str(OUT/'M4_Report.html')}
(OUT/'report_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False,indent=2))
