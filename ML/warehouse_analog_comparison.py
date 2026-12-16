"""Paired empirical analog experiment on the existing shift-work annotation.

No target-dependent role labels. Both arms call the same predictor and differ
only in grouping_field. Whole observed source-dependence groups are held out.
"""
from pathlib import Path
import hashlib
import json
import platform
import re
import sys
import subprocess
import unicodedata

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.salary_normalization import _parse_salary

RUN='2026-12-03_warehouse_role_analogs'
OUT=ROOT/'ML/experiments'/RUN
BASE=ROOT/'Analytics/vahta_extraction_20261123/results'
SOURCE=ROOT/'Data/dataset/vacancies.csv'
EXPECTED_SHA='a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e'
ROLES=('loading','packing','picking')
NAMES={'loading':'Погрузка','packing':'Упаковка','picking':'Комплектация'}
TITLE_PATTERNS={'loading':r'грузчик','packing':r'упаковщик|фасовщик|маркировщик',
                'picking':r'комплектовщик|сборщик\w* заказ'}
TASK_PATTERNS={'loading':r'(?:по|раз|за|вы)груз(?:к|оч)\w*|(?:за|раз)гружа\w*|работ\w*\s+грузчик\w*',
               'packing':r'упаковк\w*|упаковыва\w*|фасовк\w*|маркировк\w*',
               'picking':r'комплектаци\w*|комплектовк\w*|комплектова\w* (?:заказ|товар)\w*|собира\w* (?:заказ|товар)\w*|сборк\w* (?:заказ|товар|книж|продукц)\w*|подбор\w* заказ\w*|сбор\w* (?:заказ|товар)\w*|отбор\w* (?:товар|заказ)\w*'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(text):
    text=re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(text))).lower().replace('ё','е')
    return text.translate(str.maketrans({'a':'а','c':'с','e':'е','o':'о','p':'р','x':'х','y':'у','k':'к','m':'м','t':'т','b':'в','h':'н'}))


def duties(text):
    text=norm(text)
    hits={}
    for role,pattern in TASK_PATTERNS.items():
        for m in re.finditer(pattern,text):
            if re.search(r'(?:без|не требуется|не нужно|нет)\s+\w*\s*$',text[max(0,m.start()-22):m.start()]):
                continue
            hits[role]=text[max(0,m.start()-70):m.end()+100]
            break
    return hits


def title_role(text):
    hits=[k for k,p in TITLE_PATTERNS.items() if re.search(p,norm(text))]
    return hits[0] if len(hits)==1 else ''


def build_input():
    if sha(SOURCE)!=EXPECTED_SHA:
        raise ValueError('Materialize the pinned source snapshot; SHA differs')
    raw=pd.read_csv(SOURCE,dtype={'id':str},keep_default_na=False,low_memory=False)
    ready=pd.read_csv(BASE/'vacancies_decisions.csv',dtype={'id':str},keep_default_na=False)
    # This experiment predicts native shift rates, not hourly normalization:
    # missing hours must not discard an otherwise explicit shift/net amount.
    valid=[bool(p and p['unit']=='shift' and p['tax']=='net')
           for p,_ in (_parse_salary(s) for s in ready.salary_after_candidate)]
    eligible=ready.loc[valid,['id']]
    selected=ready.merge(eligible,on='id',validate='one_to_one').merge(
        raw[['id','title','description','profession','city_resolved','График','Занятость']],on='id',validate='one_to_one')
    rows=[]
    for r in selected.to_dict('records'):
        tasks=duties(r['description'])
        warehouse=re.search(r'склад\w*|распределительн\w* центр|логистическ\w* центр|\bрц\b',norm(r['description']))
        role_title=title_role(r['title'])
        role_actual=next(iter(tasks)) if len(tasks)==1 else ''
        parsed,error=_parse_salary(r['salary_after_candidate'])
        reason=[]
        if not warehouse:reason.append('warehouse_not_supported_by_description')
        if not role_title:reason.append('title_role_missing_or_mixed')
        if not role_actual:reason.append('duty_role_missing_or_mixed')
        if not parsed or parsed['unit']!='shift' or parsed['tax']!='net':reason.append('not_shift_net')
        if re.search(r'card_body_conflict|multiple_rate_options|piecework_context|cycle',r['after_reasons']):
            reason.append('existing_pay_annotation_conflict_or_piecework')
        if not r['source_dependence_group']:reason.append('employer_proxy_missing')
        if not r['city_resolved']:reason.append('placement_city_missing')
        if not reason:
            y=(parsed['low']+parsed['high'])/2 if parsed['shape']=='range' else parsed['low']
        else:y=np.nan
        rows.append({'id':r['id'],'title':r['title'],'profession_search_not_card':r['profession'],
            'role_title':role_title,'role_actual':role_actual,'role_actual_all':'|'.join(sorted(tasks)),
            'duty_evidence':json.dumps(tasks,ensure_ascii=False),'warehouse_evidence':warehouse.group() if warehouse else '',
            'source_group':r['source_dependence_group'],'employer_observed':r['employer_observed'],
            'placement_city':r['city_resolved'],'salary_raw':r['salary_before'],
            'salary_candidate':r['salary_after_candidate'],'target_shift_net':y,
            'salary_shape':parsed['shape'] if parsed else '', 'existing_pay_review':r['after_reasons'],
            'hours':r['shift_hours_for_pavel_strict'],'eligible':not reason,
            'exclusion_reason':'|'.join(reason),'source_url':r['source_url']})
    return pd.DataFrame(rows)


def predict_analogs(frame,grouping_field,min_analogs=3,min_employers=2):
    records=[]
    for _,r in frame.iterrows():
        donors=frame[(frame.source_group!=r.source_group)&
                     (frame.placement_city==r.placement_city)&
                     (frame.salary_shape==r.salary_shape)&
                     (frame[grouping_field]==r[grouping_field])]
        n=len(donors); ng=donors.source_group.nunique()
        ok=n>=min_analogs and ng>=min_employers
        values=donors.target_shift_net.quantile([.25,.5,.75]).tolist() if ok else [np.nan]*3
        records.append({'id':r.id,'role_actual':r.role_actual,'source_group':r.source_group,
                        'y':r.target_shift_net,'donor_n':n,'donor_groups':ng,
                        'p25':values[0],'prediction':values[1],'p75':values[2],
                        'donor_ids':'|'.join(sorted(donors.id)),
                        'status':'predicted' if ok else 'insufficient_analogs'})
    return pd.DataFrame(records,columns=['id','role_actual','source_group','y','donor_n','donor_groups','p25','prediction','p75','donor_ids','status'])


def evaluate(frame,min_analogs=3,min_employers=2):
    a=predict_analogs(frame,'role_title',min_analogs,min_employers).add_suffix('_title')
    b=predict_analogs(frame,'role_actual',min_analogs,min_employers).add_suffix('_actual')
    paired=a.merge(b,left_on='id_title',right_on='id_actual',validate='one_to_one')
    paired['common']=paired.prediction_title.notna()&paired.prediction_actual.notna()
    rows=[]
    for role in ROLES:
        g=paired[paired.role_actual_title==role]
        common=g[g.common]
        row={'role':role,'role_ru':NAMES[role],'n_eligible':len(g),'n_common':len(common),
             'n_title':int(g.prediction_title.notna().sum()),'n_actual':int(g.prediction_actual.notna().sum()),
             'min_analogs':min_analogs,'min_employers':min_employers}
        for arm in ['title','actual']:
            err=(common['prediction_'+arm]-common.y_title).abs()
            row['mae_'+arm]=float(err.mean()) if len(err) else None
            row['mape_'+arm]=float((err/common.y_title).mean()*100) if len(err) else None
        row['mae_delta_actual_minus_title']=(row['mae_actual']-row['mae_title']) if len(common) else None
        row['conclusion']='no_common_predictions' if not len(common) else (
            'equal' if abs(row['mae_delta_actual_minus_title'])<1e-9 else
            'actual_lower_mae' if row['mae_delta_actual_minus_title']<0 else 'title_lower_mae')
        rows.append(row)
    return paired,pd.DataFrame(rows)


def run_experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    audit=build_input()
    audit.to_csv(OUT/'selection_audit.csv',index=False)
    frame=audit[audit.eligible].reset_index(drop=True)
    frame.to_csv(OUT/'input.csv',index=False)
    if frame.empty: raise ValueError('No eligible rows; cannot claim experiment completed')
    paired,metrics=evaluate(frame)
    paired.to_csv(OUT/'predictions.csv',index=False)
    metrics.to_csv(OUT/'role_comparison.csv',index=False)
    legacy=OUT/'metrics.csv'
    if legacy.exists():legacy.unlink()  # obsolete output of this builder only
    sensitivity=[]
    for n in [2,3,5,10]:
        _,m=evaluate(frame,n,2)
        sensitivity.append(m)
    pd.DataFrame([r for m in sensitivity for r in m.to_dict('records')]).to_csv(OUT/'minimum_support_sensitivity.csv',index=False)
    bounds=frame[frame.salary_shape.eq('from')]
    primary=frame[frame.salary_shape.isin(['exact','range'])]
    _,primary_metrics=evaluate(primary)
    primary_metrics.to_csv(OUT/'closed_rate_metrics.csv',index=False)
    _,bound_metrics=evaluate(bounds)
    bound_metrics.to_csv(OUT/'lower_bound_metrics.csv',index=False)
    checks=0
    index=frame.set_index('id')
    for arm in ['title','actual']:
        for r in paired.to_dict('records'):
            donors=r['donor_ids_'+arm].split('|') if r['donor_ids_'+arm] else []
            assert r['id_'+arm] not in donors
            assert all(index.loc[i,'source_group']!=r['source_group_'+arm] for i in donors)
            checks+=1
    assert paired.id_title.tolist()==paired.id_actual.tolist()
    assumptions=[
        'Профессия в заголовке используется как операционный proxy профессии в карточке. Поле фильтра поиска не выдаётся за профессию карточки.',
        'Фактическая работа размечена однозначным положительным правилом по описанию, без ручного подтверждения. Обнаруженные правилами смешанные обязанности исключены; полнота распознавания не подтверждена.',
        'Взята готовая разметка явных ставок за смену на руки без требования почасовой нормализации. Найденные конфликты, несколько вариантов ставки и сдельные условия исключены. Фактический заработок не подтверждён.',
        'Закрытая вилка представлена серединой. Ставки «от» сравниваются только с другими нижними границами; их отдельный результат не трактуется как точность фактической зарплаты.',
        'Город публикации используется как географический proxy, не подтверждённое место работы.',
        'В аналогах фиксированы город и форма ставки. Часы, объект, льготы и нагрузка не полностью контролируются. Это ограничение интерпретации, а не равенство условий.',
        'Минимум 3 другие вакансии и 2 другие группы источников одинаков для двух вариантов; показана чувствительность к минимуму 2/5/10.',
        'Группа зависимости источников является proxy работодателя/дублей, не подтверждённым юридическим ID.',
        'Каждая группа источников целиком удерживается от подбора аналогов для её вакансий. Возврата к общей медиане при нехватке аналогов нет.',
        'Реализован отдельный сценарий эмпирических аналогов для Run All. Новая модель CatBoost не обучалась.']
    manifest={'experiment_id':RUN,'experiment_kind':'warehouse_analogs','status':'executed','task_url':'https://buildin.ai/a2ee948f-a6f2-4a6a-aa1e-78bab31de55b',
              'dataset':{'sha256':sha(SOURCE),'path':'Data/dataset/vacancies.csv'},
              'annotation_sources':{str(p.relative_to(ROOT)):sha(p) for p in [BASE/'vacancies_decisions.csv']},
              'input_sha256':sha(OUT/'input.csv'),'parameters':{'min_analogs':3,'min_employers':2,'predictor':'median',
              'fixed_context':['placement_city','salary_shape'],'baseline_grouping':'role_title','variant_grouping':'role_actual'},
              'split':'leave_one_source_dependence_group_out','n_source':len(audit),'n_eligible':len(frame),
              'n_closed':len(primary),'n_lower_bounds':len(bounds),'assumptions':assumptions,
              'validation':{'no_self_or_employer_leakage_checks':checks,'same_test_ids':True},
              'environment':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__},
              'code_sha256':sha(Path(__file__)),
              'code_git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'uncommitted_changes':bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
              'metrics':json.loads(metrics.to_json(orient='records')),
              'closed_metrics':json.loads(primary_metrics.to_json(orient='records')),
              'lower_bound_metrics':json.loads(bound_metrics.to_json(orient='records'))}
    (OUT/'experiment.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    table=['| Роль | Вакансий | Прогнозов по профессии | Прогнозов по работе | Общий тест | MAE по профессии, руб. | MAE по работе, руб. |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics.itertuples():
        table.append(f'| {r.role_ru} | {r.n_eligible} | {r.n_title} | {r.n_actual} | {r.n_common} | {r.mae_title:.2f} | {r.mae_actual:.2f} |')
    lines=['# Профессия и фактическая работа: подбор аналогов','',
           '[Ноутбук Run All](../../warehouse_role_analogs.ipynb) · [Общий журнал](../README.md)','',
           '## Основные выводы','',
           'Основной срез — точные суммы и закрытые вилки; его результаты приведены ниже. '
           'Отсутствие общих прогнозов означает, что лучший способ для этой роли определить нельзя. '
           'Нижние границы «от» оцениваются отдельно: ошибка на них относится к объявленной границе, '
           'а не фактической оплате. Все сравнения предварительные; общий победитель не установлен.', '',
           '## Основной срез: точные суммы и закрытые вилки', '',
           '```text', primary_metrics.to_string(index=False), '```', '',
           '## Дополнительный срез: нижние границы «от»', '',
           '```text', bound_metrics.to_string(index=False), '```', '',
           '## Охват всех форм ставок с раздельным подбором аналогов', '',
           *table,'',
           '## Результат','','```text',metrics.to_string(index=False),'```',
           '', 'Ошибка сравнивается только на общих ID. MAE в рублях за смену на руки; MAPE в процентах. '
           'Строки «от» оценивают заявленную нижнюю границу, а не фактическую оплату. '
           'Отдельный основной срез точных/закрытых ставок: closed_rate_metrics.csv.',
           '', '## Допущения','']+['- '+v for v in assumptions]
    lines+=['','## Критерии готовности','',
       '- Использована готовая разметка; ставки за смену на руки отобраны, источник каждой метки и исключения сохранены в selection_audit.csv.',
       '- Два вызова одной функции; меняется только grouping_field. Минимум опоры и контекст одинаковые.',
       '- Ноутбук warehouse_role_analogs.ipynb выполняет все расчёты через Run All. Сравнение на общих ID, охват отдельно по ролям.',
       '- Паспорт experiment.json, метрики, исходный срез, прогнозы и ID аналогов сохранены. Запись внесена в общий журнал.',
       '', '## Ограничения','',
       'Вывод относится к операционным текстовым меткам и этому малому срезу. Это не доказательство точности ручной разметки '
       'или причинного влияния обязанностей. При нулевом общем охвате ошибка не вычисляется и победитель не назначается. '
       'Поиск по профессии и задачам может совпасть; такой нулевой эффект является допустимым результатом.',
       '', '[Паспорт](experiment.json) · [Метрики](role_comparison.csv) · [Срез](input.csv) · [Прогнозы](predictions.csv) · '
       '[Закрытые ставки](closed_rate_metrics.csv) · [Чувствительность](minimum_support_sensitivity.csv)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return metrics,manifest
