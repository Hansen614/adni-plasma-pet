"""Independently check saved cohorts and write aggregate deliverables; no model fit."""
from pathlib import Path
import html
import json
import shutil
import sys
import pandas as pd
import numpy as np

ROOT = Path('.')
DATA = ROOT / 'database'
OUT = ROOT / 'outputs/ADNI_Cohort_Audit_20261106'
DELIVERY = Path(__file__).resolve().parents[1] / 'outputs/ADNI_Cohort_Audit_20261106'
DELIVERY.mkdir(parents=True, exist_ok=True)


def save(df, path):
    df.to_csv(path, index=False, encoding='utf-8-sig')


def table(df):
    return df.to_html(index=False, border=0, na_rep='—', float_format=lambda x: f'{x:.1f}', escape=True)


raw_fdg = pd.read_csv(next(DATA.glob('UCBERKELEYFDG*.csv')))
raw_fdg = raw_fdg.pivot(index=['RID', 'EXAMDATE'], columns='ROINAME', values='MEAN')
verified = []
for folder in [OUT, OUT / 'registry_date_sensitivity']:
    flow = pd.read_csv(folder / 'cohort_flow.csv')
    summary = pd.read_csv(folder / 'cohort_summary.csv')
    dx = pd.read_csv(folder / 'restricted/diagnosis_date_audit.csv', low_memory=False)
    dx['dx_date'] = pd.to_datetime(dx.dx_date)
    dx = dx[dx.DIAGNOSIS.isin([1, 2, 3]) & dx.dx_date.notna() & dx.HAS_QC_ERROR.ne(1)]
    groups = {rid: g for rid, g in dx.groupby('RID')}
    for s in summary.to_dict('records'):
        route, window = s['route'], s['window_days']
        c = pd.read_csv(folder / 'restricted' / f'cohort_{route}_{window}d.csv')
        candidates = pd.read_csv(folder / 'restricted' / f'{route}_all_candidate_pairs.csv')
        c['blood_date'] = pd.to_datetime(c.blood_date)
        c['pet_date'] = pd.to_datetime(c.pet_date)
        c['dx_date'] = pd.to_datetime(c.dx_date)
        assert len(c) == s['subjects'] and c.RID.is_unique
        assert c.label.eq('CN').sum() == s['CN'] and c.label.eq('MCI').sum() == s['MCI']
        assert (c.pet_date - c.blood_date).abs().dt.days.le(window).all()
        assert (c.dx_date - c.blood_date).abs().dt.days.le(90).all()
        assert not c.observed_diagnosis_conflict.any()
        educ_dates = pd.to_datetime(c.education_source_date)
        assert educ_dates[c.education_years.notna()].le(c.loc[c.education_years.notna(), 'blood_date']).all()
        assert c.age_at_blood_years_approx.dropna().between(40, 110).all()
        minima = candidates.groupby('RID').blood_pet_gap_days.min()
        assert c.set_index('RID').blood_pet_gap_days.eq(minima.reindex(c.RID).values).all()
        for row in c.itertuples():
            g = groups[row.RID]
            dist = (g.dx_date - row.blood_date).abs().dt.days
            nearest = g[dist.eq(dist.min())]
            assert set(nearest.DIAGNOSIS) == {row.dx_label}
            assert int(dist.min()) == row.dx_gap_days
            dates = [row.blood_date, row.pet_date, row.dx_date]
            assert set(g[g.dx_date.between(min(dates), max(dates))].DIAGNOSIS) == {row.dx_label}
            if route.startswith('FDG'):
                q = raw_fdg.loc[(row.RID, row.pet_date.strftime('%Y-%m-%d'))]
                assert np.isclose(row.FDG_SUVR, q.MetaROI/q.Top50PonsVermis)
                assert row.qc_pass_records > 0
                if route == 'FDG_strict':
                    assert row.qc_fail_records == 0 and row.qc_unknown_records == 0
            else:
                assert row.qc_flag == 2 and row.TRACER == route.split('_')[1]
        f = flow[(flow.route == route) & (flow.window_days == window)]
        assert f.subjects.is_monotonic_decreasing
        assert f.excluded_at_stage.sum() + len(c) == f.iloc[0].subjects
        if window == 180:
            c365 = pd.read_csv(folder / 'restricted' / f'cohort_{route}_365d.csv')
            assert set(c.RID) <= set(c365.RID)
        verified.append({'date_policy': folder.name, 'route': route, 'window_days': window,
                         'subjects': len(c), 'independent_checks_passed': True})
save(pd.DataFrame(verified), OUT / 'independent_validation.csv')

# Exercise ambiguity and transition rules on small adversarial examples.
from cohort_audit import nearest_diagnosis, has_conflict
g = pd.DataFrame({'dx_date': pd.to_datetime(['2020-01-01', '2020-01-03']),
                  'dx_label': [1, 2], 'dx_ambiguous': [False, False],
                  'dx_source_rows': ['2','3'], 'dx_date_sources': ['observed','observed']})
assert nearest_diagnosis(g, pd.Timestamp('2020-01-02'))['status'] == 'ambiguous_nearest_diagnosis'
assert has_conflict(g, pd.Timestamp('2020-01-01'), pd.Timestamp('2020-01-03'), 1)
g.dx_label = 1
assert nearest_diagnosis(g, pd.Timestamp('2020-01-02'))['date'] == pd.Timestamp('2020-01-01')
assert not has_conflict(g, pd.Timestamp('2020-01-01'), pd.Timestamp('2020-01-03'), 1)

summary = pd.read_csv(OUT / 'cohort_summary.csv')
regsummary = pd.read_csv(OUT / 'registry_date_sensitivity/cohort_summary.csv')
flow = pd.read_csv(OUT / 'cohort_flow.csv')
phases = pd.read_csv(OUT / 'cohort_phase_counts.csv')
inventory = pd.read_csv(OUT / 'file_inventory.csv')
checks = json.loads((OUT / 'audit_checks.json').read_text())
names = {'FDG_strict':'FDG：同日质控无冲突', 'FDG_any_pass_review':'FDG：同日至少一次通过（待复核）',
         'AMY_FBP':'Amyloid：FBP', 'AMY_FBB':'Amyloid：FBB', 'AMY_NAV':'Amyloid：NAV'}

comparison = summary[['route','window_days','subjects','CN','MCI']].merge(
    regsummary[['route','window_days','subjects','CN','MCI']], on=['route','window_days'], suffixes=('_primary','_registry'))
membership = []
for row in comparison.to_dict('records'):
    name = f"cohort_{row['route']}_{row['window_days']}d.csv"
    a = pd.read_csv(OUT/'restricted'/name)
    b = pd.read_csv(OUT/'registry_date_sensitivity/restricted'/name)
    m = a.merge(b, on='RID', suffixes=('_a','_b'))
    membership.append({'route':row['route'],'window_days':row['window_days'],
                       'shared_subjects':len(m),'changed_labels_in_shared':int(m.label_a.ne(m.label_b).sum()),
                       'only_primary':len(set(a.RID)-set(b.RID)), 'only_registry':len(set(b.RID)-set(a.RID))})
comparison = comparison.merge(pd.DataFrame(membership), on=['route','window_days'])
save(comparison, OUT/'date_policy_comparison.csv')

# Suggested subsets are literal subsets of the preselected cohort, not reselected pairs.
subgroups=[]
for route, phase, panel in [('FDG_strict',None,'Q'),('AMY_FBP','ADNI4','F'),('AMY_FBB','ADNI4','F')]:
    c=pd.read_csv(OUT/'restricted'/f'cohort_{route}_365d.csv')
    if phase:
        c=c[c.blood_phase.eq(phase)]
    complete=c[['pT217_F','AB42_AB40_F',f'NfL_{panel}',f'GFAP_{panel}',
                'age_at_blood_years_approx','sex_code','education_years']].notna().all(axis=1)
    subset=c[complete]
    subset_name=f'{route}_{phase or "all_phases"}_panel_{panel}_demographics_complete'
    save(subset, OUT/'restricted'/f'{subset_name}.csv')
    subgroups.append({'subset':subset_name,'paired_subjects':len(c),'complete_subjects':len(subset),
                     'complete_CN':int(subset.label.eq('CN').sum()),'complete_MCI':int(subset.label.eq('MCI').sum())})
save(pd.DataFrame(subgroups), OUT/'analysis_ready_subsets.csv')

# Aggregate descriptive statistics; never export birth dates in this report.
descriptive=[]
for route in ['FDG_strict','AMY_FBP','AMY_FBB']:
    c=pd.read_csv(OUT/'restricted'/f'cohort_{route}_365d.csv')
    for label,g in c.groupby('label'):
        descriptive.append({'route':route,'label':label,'N':len(g),
            'age_observed':g.age_at_blood_years_approx.count(), 'age_mean':g.age_at_blood_years_approx.mean(),
            'age_sd':g.age_at_blood_years_approx.std(),'female_n':int(g.sex_code.eq(2).sum()),
            'education_mean':g.education_years.mean(),'blood_pet_gap_median_days':g.blood_pet_gap_days.median()})
save(pd.DataFrame(descriptive),OUT/'cohort_descriptives.csv')

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, route in zip(axes, ["FDG_strict", "AMY_FBP"]):
    d = phases[(phases.route == route) & (phases.window_days == 365)]
    ax.bar(d.blood_phase, d.CN, label="CN", color="#237D9B")
    ax.bar(d.blood_phase, d.MCI, bottom=d.CN, label="MCI", color="#E49D39")
    ax.set(title=route, ylabel="Participants", xlabel="Blood collection phase")
    ax.legend()
fig.suptitle("Diagnosis by study phase · 365-day pairing window")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"phase_balance.{ext}", dpi=150)
plt.close(fig)

display=summary[['route','window_days','subjects','CN','MCI','quanterix_panel_complete','fujirebio_panel_complete','gap_median_days']].copy()
display['route']=display.route.map(names)
display.columns=['路线','配对窗口（天）','人数','CN','MCI','四项血液完整：NfL/GFAP用Q','四项血液完整：NfL/GFAP用F','血液–PET间隔中位数（天）']
stages={'blood_source_subjects':'血液表独立患者','blood_eligible_subjects':'血液记录有效','any_pet_record':'同一RID有FDG',
        'qc_eligible_pet':'至少一次符合保守质控的FDG','within_blood_pet_window':'最近血液–PET配对≤365天',
        'nearest_diagnosis_unambiguous':'最近诊断无歧义','diagnosis_within_90d':'诊断距血液≤90天',
        'CN_or_MCI':'诊断为CN或MCI','no_observed_label_conflict':'跨配对时间段未见诊断冲突'}
fdgflow=flow[(flow.route=='FDG_strict')&(flow.window_days==365)][['stage','subjects','excluded_at_stage']].copy()
fdgflow.stage=fdgflow.stage.map(stages);fdgflow.columns=['筛选步骤','保留人数','此步排除人数']
primaryreg=comparison[comparison.window_days==365][['route','subjects_primary','subjects_registry','shared_subjects','changed_labels_in_shared','only_primary','only_registry']].copy()
primaryreg.route=primaryreg.route.map(names)
primaryreg.columns=['路线','主口径人数','访视日期口径人数','两者共有','共有者标签变化','仅主口径','仅访视口径']
inv=inventory[['file','bytes','rows','columns','subjects']].copy()
inv.columns=['文件','字节','行数','列数','RID人数']
body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADNI 血液–PET 配对与样本量核查</title>
<style>body{{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#243540;max-width:1120px;margin:40px auto;padding:0 24px;line-height:1.65}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:36px}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:18px 0}}th,td{{border-bottom:1px solid #dbe3e8;padding:9px;text-align:left}}th{{background:#f0f5f7}}.lead{{background:#eaf4f6;padding:18px 22px;border-left:5px solid #237D9B}}.note{{background:#fff4df;padding:16px}}img{{max-width:100%}}code{{overflow-wrap:anywhere}}a{{color:#17678a}}small{{color:#61727b}}@media print{{body{{margin:15px}}h2{{break-after:avoid}}table,img{{break-inside:avoid}}}}</style>
<h1>ADNI 血液–PET 配对与样本量核查</h1><p><small>本地数据快照：文件名 05Nov2026；分析日期：2026-11-06。仅研究可行性统计，尚未训练模型。</small></p>
<div class="lead"><b>15 份文件均可读取，当前表格阶段所需资料已齐。</b>保守 FDG 主口径得到 <b>259 人：CN 84、MCI 175</b>；四项血液指标与年龄、性别、教育同时完整者 <b>250 人：CN 82、MCI 168</b>。数据足以开始表格模型，但需先处理研究阶段与分组的明显关联。无需继续无差别下载数据库或原始影像。</div>
<h2>1. 文件是否齐全</h2><p>已包含血液、FDG定量、amyloid定量、诊断、人口学、访视登记、FDG质控与扫描元数据、数据字典和三份方法说明。这里只确认本地文件可读、字段覆盖及内部一致性；没有门户下载清单，不能据此证明与IDA服务器发布内容逐字节一致。SHA-256已记录，便于后续追溯。</p>{table(inv)}
<h2>2. 配对规则</h2><ol>
<li>用稳定患者标识 RID 跨表配对，校验可用 PTID 一致性。每条路线每人只保留一组；先按血液–PET实际记录日期差最小选择，再检查诊断。平局按较早血液日期、PET日期、源行号裁决。不会为了纳入更多人而改选诊断更有利的远期配对。</li>
<li>主配对窗口≤365天，敏感性窗口≤180天；这是对12/6个月的固定天数实现。血液使用EXAMDATE，FDG使用EXAMDATE，amyloid使用SCANDATE，不使用上传或处理日期。血液表日期尚未通过独立标本采集清单确认。</li>
<li>主诊断采用距血液日期最近且≤90天的DXSUM有效记录：1=CN，2=MCI，3=痴呆。最近诊断为痴呆时排除。等距不同标签、同日冲突，或血液/PET/标签日期覆盖区间内有不同诊断时排除。未观察到转归不代表临床稳定已证实。</li>
<li>REGISTRY按RID+PHASE+原始VISCODE唯一日期匹配；不单用跨阶段或ADNI4四舍五入后的VISCODE2。主口径保留已有诊断日期，仅补缺失日期；另外完整重跑“优先访视日期”口径。</li>
<li>血液非正数及缺失值不作有效浓度，无插补。p-tau217和Aβ42/40使用F平台；NfL/GFAP的Quanterix(Q)与Fujirebio(F)分别统计，不混填。释放数据中注明已验证的Batch 3保留并标记，后续应做批次敏感性分析。</li>
<li>人口学：出生月份跨记录冲突时年龄置缺失，按唯一出生月15日估算年龄；性别仅用一致的有效编码；教育取抽血日期当日或之前最近有效记录，不从未来访视填补。保留源行及冲突标记。</li></ol>
<h2>3. 真实配对人数</h2>{table(display)}
<p>“四项血液完整”指p-tau217、Aβ42/40、NfL、GFAP；Q/F两栏只区别后两项平台。不同PET路线可能有同一患者，<b>各行人数不能相加</b>。放宽同日QC后会重新选择最近配对，因此不同QC路线并不保证患者集合嵌套。</p>
<h2>4. FDG筛选损耗与可用特征</h2>{table(fdgflow)}
<p>FDG文件共3,762次扫描，含MetaROI和Top50PonsVermis两行。按下载方法文件计算 <code>FDG_SUVR = MEAN(MetaROI) / MEAN(Top50PonsVermis)</code>；这是<b>一个复合代谢指标</b>，不是一组独立脑区特征，也不是3D影像输入。</p>
<p>按RID+日期关联质控：3,311次仅见通过，449次同日同时存在通过和失败，2次无精确日期匹配。主路线排除同日冲突，复核路线要求当日至少一次通过。FDG定量表缺少影像序列ID，故这些仍是扫描日期层面的证据，不能宣称逐影像精确QC已完成。主队列259人均匹配扫描已执行的元数据。</p>
<p>amyloid主路线仅使用流水线 <code>qc_flag=2</code>，不把部分通过或失败记录混入；FBP/FBB/NAV分别统计。相同患者、日期、示踪剂有多张通过影像时按最低数值LONIUID选择，记录重复数量。流水线通过不等同于独立原始扫描目视复核。</p>
<h2>5. 新补资料带来的核查结果</h2><p>原诊断表110行缺日期，经唯一访视匹配后剩8行；补回的102行中59行有1/2/3有效诊断。已有诊断日期与登记日期相差超过90天的记录有952行，说明两者不能未经说明直接替换。</p>
{table(primaryreg)}
<p>FDG主口径259人与访视口径261人共有255人，共有患者标签未改变；人数接近也不表示个体名单完全相同。以各自配对两端附近90天诊断均一致再收紧，FDG主口径为250人（CN84、MCI166）。这与“四项血液+人口学完整”的250人是不同筛选条件。</p>
<p>FDG队列8人出生月份存在跨记录冲突，年龄暂缺；1人缺Aβ42/40；其余性别及历史教育资料可用，最终完整资料250人。主队列3人的血液日期距相应REGISTRY访视超过90天，已保留标记待核对，未擅自改写抽血日期。</p>
<h2>6. 下一步路线判断</h2><img src="phase_balance.png" alt="FDG与FBP队列按血液研究阶段分层的CN/MCI人数">
<p class="note"><b>FDG的主要限制是分组与研究阶段相关：</b>ADNI3为CN5/MCI149，而ADNI1+ADNI2为CN79/MCI24。仅随机划分得到的好成绩可能来自阶段、招募或采集差异；这些统计本身不能证明模型有疾病识别能力。阶段分层评估、年龄/性别/教育基线和阶段预测基线应先于复杂融合。</p>
<p>建议保留FDG作原开题方向的探索，同时优先评估单示踪剂FBP备选：主口径537人，研究阶段内两类均有较好覆盖。仅取已选配对中的ADNI4子集，有308人（CN201/MCI107），四项血液均可用F平台；加入完整人口学后293人（CN190/MCI103）。这能减少跨阶段、跨平台混杂，但仍需核对批次和PET资料。它是当前已选配对子集，不代表重新专门搜索ADNI4后的最大样本量。</p>
{table(pd.DataFrame(subgroups))}
<p>先锁定一条主要路线及日期口径，再在完全相同的患者集合上比较人口学、血液、PET、融合模型。采用患者级分割，并在训练折内完成标准化和任何插补，报告交叉验证及不确定性；不要把站点、研究阶段、上传时间等元数据无意当作诊断捷径。当前人数只支持课程可行性判断，不是正式功效分析，也不足以单凭数量保证从头训练3D CNN。</p>
<h2>7. 还需要下载什么</h2><ul>
<li><b>当前表格配对与基线建模：无需再补下载。</b>PTDEMOG与REGISTRY已纳入本次结果。</li>
<li>确定以amyloid为主要路线后，再核对对应示踪剂的扫描元数据/采集质控（例如门户中的AV45、FBB、NAV对应表，名称以当前目录为准）。现有PETQC/PETC3是本次FDG质控依据，不能直接充当全部amyloid原始采集QC。</li>
<li>若课程确实要求图像网络，再按最终入组名单下载一种示踪剂、一种预处理版本的PET影像及影像清单，用LONI影像/序列标识核对。当前无需全量下载。</li>
<li>APOE和认知量表属于后续扩展。当前CN/MCI目标下，不能随意把参与诊断的认知量表当作普通预测输入。</li></ul>
<h2>8. 交付与验证</h2><p>已完成20个“路线×窗口×诊断日期口径”队列的独立复核：人数/类别、每人一条、最近配对、日期窗口、诊断一致性、FDG比值、QC条件、筛选损耗及180天队列嵌套均通过。另检查等距诊断冲突与时间段转归边界。未做模型拟合、影像视觉检查或正式临床验证。</p>
<p>汇总文件：<a href="cohort_summary.csv">样本量</a> · <a href="cohort_flow.csv">筛选流程</a> · <a href="cohort_feature_coverage.csv">缺失率</a> · <a href="date_policy_comparison.csv">日期敏感性</a> · <a href="analysis_ready_subsets.csv">完整资料子集</a> · <a href="cohort_descriptives.csv">描述统计</a> · <a href="file_inventory.csv">文件与校验值</a>。</p>
<p>患者级名单、所有候选配对、逐步排除原因及来源行号仅保存在本地项目的 <code>outputs/ADNI_Cohort_Audit_20261106/restricted/</code>；另一日期口径保存在 <code>registry_date_sensitivity/</code>。同目录保存分析规则和可复现程序，原始database未改动。</p>
<p><small>方法依据：下载的三份Methods PDF与DATADIC；补充参考 <a href="https://adni.loni.usc.edu/quick-start-guide-asset/diagnostic.html">ADNI诊断字段说明</a>、<a href="https://adni.loni.usc.edu/quick-start-guide-asset/anatomy2.html">ADNI表结构与标识说明</a>。当前结论来自本地文件的实际计算。</small></p></html>'''
(OUT/'ADNI_Cohort_Report.html').write_text(body, encoding='utf-8')
for name in ['cohort_audit.py','verify_and_report.py']:
    shutil.copy2(Path(__file__).with_name(name),OUT/name)
print(json.dumps({'cohort_checks':len(verified),'report':str(DELIVERY/'ADNI_Cohort_Report.html'),
                  'subsets':subgroups},ensure_ascii=False,indent=2))
