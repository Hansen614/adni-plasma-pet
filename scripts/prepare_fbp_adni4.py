"""Prepare the user-selected FBP/ADNI4 project snapshot; no model fitting."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

BASE = Path('.')
SOURCE = BASE / 'outputs/ADNI_Cohort_Audit_20261106/restricted/cohort_AMY_FBP_365d.csv'
OUT = Path(__file__).resolve().parents[1] / 'outputs/FBP_ADNI4_Project_v01'
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'restricted').mkdir(exist_ok=True)

def save(df, name, private=False):
    df.to_csv(OUT/('restricted' if private else '')/name,index=False,encoding='utf-8-sig')

all_fbp = pd.read_csv(SOURCE)
c = all_fbp[all_fbp.blood_phase.eq('ADNI4')].copy().sort_values('RID')
assert len(c)==308 and c.RID.is_unique
assert c.TRACER.eq('FBP').all() and c.qc_flag.eq(2).all()
assert c.pet_visit.str.startswith('4_').all()
blood = ['pT217_F','AB42_AB40_F','NfL_F','GFAP_F']
demo = ['age_at_blood_years_approx','sex_female','education_years']
c['sex_female'] = c.sex_code.map({1:0,2:1})
c['target_mci'] = c.label.map({'CN':0,'MCI':1})
features = demo+blood+['SUMMARY_SUVR']
eligible = c[features].notna().all(axis=1)
c['model_eligible'] = eligible
c['missing_model_fields'] = c[features].apply(lambda r:'|'.join(r.index[r.isna()]),axis=1)
train = c[eligible].copy()
assert len(train)==293
assert train[blood+['SUMMARY_SUVR']].gt(0).all().all()
assert train.target_mci.value_counts().to_dict()=={0:190,1:103}

# Stable patient-level stratification, shared by all four comparisons.
seed=20261106
rng=np.random.default_rng(seed)
train['outer_fold']=0
for label in [0,1]:
    indices=train.index[train.target_mci.eq(label)].to_numpy()
    rng.shuffle(indices)
    train.loc[indices,'outer_fold']=np.arange(len(indices))%5+1
assert train.groupby('outer_fold').target_mci.nunique().eq(2).all()
assert len(set(train.RID))==len(train)
save(c,'cohort_308_with_eligibility.csv',True)
save(train[['RID','PTID','LONIUID','target_mci','outer_fold']+features], 'model_matrix_293.csv',True)
save(train,'cohort_293_with_provenance.csv',True)
save(train[['RID','target_mci','outer_fold']],'fixed_outer_folds.csv',True)
folds=train.groupby(['outer_fold','label']).size().unstack(fill_value=0).reset_index()
save(folds,'fold_summary.csv')
missing=pd.DataFrame({'field':features,'missing_among_308':[int(c[x].isna().sum()) for x in features]})
save(missing,'missingness.csv')

summary={'version':'0.1','prepared_date':'2026-11-06','status':'prepared_not_trained',
         'source_cohort_n':308,'model_cohort_n':293,'CN':190,'MCI':103,
         'missing_age_n':11,'missing_education_n':4,
         'pair_gap_median_days_all308':float(c.blood_pet_gap_days.median()),
         'pair_gap_max_days_all308':int(c.blood_pet_gap_days.max()),
         'complete_case_180d_n':int(train.blood_pet_gap_days.le(180).sum()),
         'complete_case_both_diagnoses_90d_n':int(train.both_diagnoses_concordant_90d.sum()),
         'complete_case_batch3_n':int(train.batch3_comment.sum()),
         'pet_sites':int(train.pet_site.nunique()),
         'all_pet_visits_start_with_4':True,
         'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
(OUT/'cohort_snapshot.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
config={
 'title':'Incremental Value of Plasma Biomarkers and Amyloid PET for CN–MCI Classification in ADNI4',
 'primary_question':'Does adding FBP amyloid PET to plasma biomarkers and demographics improve held-out CN/MCI discrimination?',
 'population':'Literal ADNI4-blood subset of preselected AMY_FBP_365d cohort; PET visits verified as ADNI4. Not a new search maximizing ADNI4 pairs.',
 'primary_cohort':'293 complete cases, one row per RID; CN=0, MCI=1. This is not an AD dementia diagnosis or future conversion endpoint.',
 'date_policy':'Carry forward observed DXSUM date with unique REGISTRY fill for missing dates. Pair gap <=365d, blood-label gap <=90d, no observed interval label conflict. Registry-preferred labels tested separately.',
 'blood_features':blood,'blood_platform':'Fujirebio only',
 'primary_pet_feature':'SUMMARY_SUVR, whole-cerebellum normalized, as recommended for cross-sectional analysis by downloaded Berkeley Methods. CENTILOIDS retained for description, not added alongside equivalent summary SUVR.',
 'models':{'M0_demographics':demo,'M1_blood':demo+blood,'M2_pet':demo+['SUMMARY_SUVR'],'M3_fusion':features},
 'estimator':'L2-regularized logistic regression; same estimator family for all models',
 'preprocessing':'Predeclared log2 for the four positive blood features; standardize continuous inputs within each training fold only. Sex binary. Primary analysis has no imputation.',
 'validation':{'outer':'Fixed five patient-stratified folds in fixed_outer_folds.csv, seed 20261106, shared by all models',
               'inner':'Three-fold stratified CV inside each outer training fold to choose C from [0.1,1,10] by ROC AUC; preprocessing also fitted inside inner training folds',
               'primary_metric':'Pooled out-of-fold ROC AUC; also report fold-level AUCs',
               'primary_comparison':'Paired out-of-fold AUC difference M3_fusion minus M1_blood',
               'secondary_comparison':'M3_fusion minus M2_pet',
               'secondary_metrics':['balanced_accuracy','sensitivity_MCI','specificity_CN','average_precision','Brier_score'],
               'classification_threshold':'Fixed 0.5 for descriptive sensitivity/specificity; any later threshold tuning must occur on training folds only',
               'uncertainty':'Patient-level paired bootstrap of fixed out-of-fold predictions; label intervals as conditional on this CV run, not capturing full retraining variability',
               'external_validation':'None in v0.1; do not claim clinical deployment or cross-cohort generalization'},
 'sensitivity_analyses':['<=180-day pairing, 292 complete cases','both blood and PET diagnoses within90d and concordant, 285 complete cases',
                         'exclude marked Batch3:212 complete cases; keep Batch3 in main analysis because release methods report validation',
                         'REGISTRY-preferred diagnosis date, with membership/label changes reported',
                         'site-disjoint grouped folds, verify both classes and report reduced precision'],
 'exclude_from_predictors':['RID','PTID','LONIUID','outer_fold','AMYLOID_STATUS','clinical cognitive diagnostic scales','source rows','visit codes','processing timestamps','QC flags','batch indicators'],
 'later_extension':'Predefine a small regional PET feature set after the baseline; no outcome-guided selection from all available ROI columns. Image neural network requires matched images and explicit additional scope.',
 'pending_checks':['Amyloid acquisition-level QC and exact LONI image/series mapping; current qc_flag=2 is processing-pipeline evidence',
                   'Confirm diagnosis-date policy and specimen-associated dates before final report',
                   'Describe complete-case exclusions and assess site/batch confounding'],
 'sources':['ADNI_UCBerkeley_AmyloidPET_Methods_v3_2025-06-30.pdf','ADNI_UPENN_PLASMA_FUJIREBIO_QUANTERIX_METHODS_20260807.pdf',
            'ADNI_Cohort_Audit_20261106/rules.json']}
(OUT/'analysis_plan_v01.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FBP＋ADNI4 项目起步方案</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;max-width:920px;margin:40px auto;padding:0 24px;color:#243540;line-height:1.8}h1{font-size:26px}h2{font-size:20px;margin-top:30px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}th{background:#eef5f7}.lead{padding:18px;background:#eef5f7}code{font-size:13px}</style>
<h1>FBP＋ADNI4：项目起步方案 v0.1</h1><p>2026-11-06 · 已整理数据和固定验证划分；尚未训练模型。该版本保留待核查项目，不等于最终锁库。</p>
<p class="lead"><b>主问题：</b>在ADNI4参与者中，把血浆标志物与FBP淀粉样蛋白PET结合，能否比单独使用其中一种信息，更好地区分CN与MCI？<br>主分析为同一批293人：CN190、MCI103。不能把这个任务称为已验证的“AD诊断模型”。</p>
<h2>已经完成</h2><p>从原有配对队列保留血液属于ADNI4的308人，并确认PET访视代码也均为ADNI4。四项血液指标全部有Fujirebio平台数值；11人年龄资料存在冲突、4人缺合适时间的教育资料，主分析暂用其余293名完整资料参与者。保留308人的完整排除清单，不删除原始数据。全部308人的血液–PET间隔中位数8天，最大184天。</p>
<h2>第一轮只比较四个可解释模型</h2><table><tr><th>模型</th><th>输入</th><th>要回答的问题</th></tr>
<tr><td>M0 人口学</td><td>年龄、性别、教育年限</td><td>背景资料本身能区分多少？</td></tr>
<tr><td>M1 血液</td><td>M0＋p-tau217、Aβ42/40、NfL、GFAP</td><td>血液提供多少信息？</td></tr>
<tr><td>M2 PET</td><td>M0＋总体SUMMARY_SUVR</td><td>总体Aβ负担提供多少信息？</td></tr>
<tr><td>M3 融合</td><td>M0＋四项血液＋总体SUMMARY_SUVR</td><td>组合后是否有可靠增益？</td></tr></table>
<p>按照下载的Berkeley方法说明，横断面分析先用已按全小脑归一化的SUMMARY_SUVR。Centiloid用于描述，不与同一总体SUVR重复作为两份独立信息输入。所有模型先使用同一种带正则化的逻辑回归，避免把算法差别误认为融合优势。</p>
<h2>怎样保证比较公平</h2><p>已固定五份患者级分层验证名单，四个模型共用。每次用四份训练、一份验证，轮换五次，使每个人得到一次未用于训练该模型的预测。参数只在训练部分内部选择；标准化只学习训练数据。主要看融合相对血液模型的ROC AUC增量，并报告平衡准确率、MCI敏感度、CN特异度和预测校准。单报准确率不够：本队列全部猜CN也约有64.8%准确率。</p>
<h2>先后顺序与产物</h2><ol><li><b>队列质控与描述表：</b>检查数值分布、站点、批次、日期和CN/MCI基本资料；单独保留15名未进入完整资料分析者的原因。</li><li><b>第一轮模型比较：</b>用同一293人、固定五份名单运行四模型，输出验证预测、性能比较和不确定性，不凭一轮分数下临床结论。</li><li><b>稳健性检查：</b>180天窗口剩292人；两端附近诊断均一致剩285人；排除有备注的Batch3剩212人。另比较登记日期口径及按站点分组验证。各敏感性分析分别运行，不将这些人数相加。</li><li><b>再决定扩展：</b>若基础流程可靠，再加入少量预先定义的脑区PET特征；三维图像网络需要另行匹配下载影像。</li></ol>
<h2>目前证据的边界</h2><p>FBP测量Aβ病理负担，CN/MCI是临床认知分组。主标签取自DXSUM，而非PET阳性字段；不会把PET阳性作为结果、同时又把定义阳性的PET数值作为输入。研究限于当前ADNI4样本，尚无外部验证。处理流水线qc_flag=2已核实，原始采集质控及影像序列对应关系仍需核对。批次3官方说明报告经验证后释放，主分析保留，另作排除敏感性分析。</p>
<p>技术参数保存在analysis_plan_v01.json。患者级建模表、固定划分及完整来源位于restricted子目录。所有模型仅使用方案列出的特征；RID、访视、处理日期和诊断相关量表不得自动进入输入。</p></html>'''
(OUT/'Project_Start.html').write_text(body,encoding='utf-8')
shutil.copy2(Path(__file__),OUT/'prepare_fbp_adni4.py')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print(folds.to_string(index=False))
