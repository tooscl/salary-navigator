"""Pinned ablation and city pooling research; reuses the repository salary pipeline."""
from pathlib import Path
import hashlib
import json
import platform
import re
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ML'))
import salary_gold as gold
import salary_routing as routing
import run_salary_routing as runner

FEATURE_OUT = ROOT / 'ML/experiments/2026-12-09_segment_name_feature'
CITY_OUT = ROOT / 'ML/experiments/2026-12-09_city_pooling'
DATA_SHA = 'a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e'
CITY_SHA = 'aefd11fd133881c348e0138b273a300ec6b3909c8f61d8d1d5ffc5e85021ec0d'
UNKNOWN = '__UNKNOWN_SEGMENT__'
Q = ['p25', 'p50', 'p75']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def segment_names(frame):
    # Deliberately never read raw segments, salary, target or training outcomes.
    return routing.segment_key(frame)


def with_segment(frame, known):
    out = frame.copy()
    names = segment_names(out)
    out['segment_name'] = names.where(names.isin(known), UNKNOWN)
    return out


def prepare():
    raw, sha = gold.load_snapshot()
    if sha != DATA_SHA:
        raise ValueError('Pinned dataset SHA differs')
    rows = routing.prepare(raw)
    rows['segment_key'] = segment_names(rows)
    return rows


def valid(frame):
    return frame.eligible & frame.city_resolved.ne('') & frame.profession_resolved.ne('')


def metrics(rows, *, point='p50'):
    good = np.isfinite(rows[[*Q, point]].to_numpy(dtype=float)).all(axis=1)
    s = rows.loc[good]
    result = {'available_n':len(rows), 'predicted_n':len(s), 'forecast_coverage':len(s)/len(rows) if len(rows) else None,
              'source_groups':s.group.nunique(), 'cities':s.city_resolved.nunique()}
    if len(s):
        y = s.y.to_numpy(float); q = s[Q].to_numpy(float); err = np.abs(y-s[point].to_numpy(float))
        result.update(mae=float(err.mean()), mape_pct=float((err/y).mean()*100),
                      relative_pinball=float((gold.losses(y,q)/y[:,None]).mean()),
                      interval_coverage=float(((y>=q[:,0])&(y<=q[:,2])).mean()))
    return result


def safe_json(path, value):
    def convert(x):
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.floating): return float(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=convert,allow_nan=False)+'\n')


def bootstrap_delta(pred, left, right):
    a=pred[pred.arm.eq(left)].set_index(['source','id'])
    b=pred[pred.arm.eq(right)].set_index(['source','id'])
    if not a.index.equals(b.index): b=b.reindex(a.index)
    ok=a.p50.notna()&b.p50.notna()
    d=(np.abs(b.loc[ok].y-b.loc[ok].p50)-np.abs(a.loc[ok].y-a.loc[ok].p50))/a.loc[ok].y
    block=pd.DataFrame({'delta':d.to_numpy(),'group':a.loc[ok].group.to_numpy()}).groupby('group').delta.agg(['sum','count'])
    if len(block)<2: return {'paired_n':len(d),'source_groups':len(block),'ci95':None}
    draws=np.random.default_rng(42).integers(0,len(block),size=(2000,len(block)))
    boot=block['sum'].to_numpy()[draws].sum(1)/block['count'].to_numpy()[draws].sum(1)
    return {'paired_n':len(d),'source_groups':len(block),'metric':'relative absolute error, with minus without',
            'delta':float(d.mean()),'ci95':[float(x) for x in np.quantile(boot,[.025,.975])],'resamples':2000,'seed':42}


def run_feature(rows=None):
    out=FEATURE_OUT;out.mkdir(parents=True,exist_ok=True)
    rows=prepare() if rows is None else rows
    predictions=[];splits=[];folds=[]
    for fold in range(3):
        train,val,test=runner.split_fold(rows,fold)
        train,val,test=[x.loc[valid(x)].copy() for x in (train,val,test)]
        assert set(train.group).isdisjoint(val.group) and set(train.group).isdisjoint(test.group)
        assert set(val.group).isdisjoint(test.group)
        known=set(segment_names(train))
        support=train.groupby('segment_key').agg(n=('id','size'),groups=('group','nunique'))
        supported=routing.support(train,routing.CONTEXT,*routing.MIN_CONTEXT).index
        can=test[routing.CONTEXT].apply(tuple,axis=1).isin(supported)
        names=segment_names(test)
        test['segment_status']=np.where(~names.isin(known),'unknown',np.where(names.map(support.n).lt(30)|names.map(support.groups).lt(10),'rare','supported'))
        for part,frame in [('train',train),('validation',val),('test',test)]:
            splits.extend({'fold':fold,'part':part,'source':r.source,'id':r.id,'group':r.group} for r in frame.itertuples())
        for arm,columns in [('without_segment',routing.FEATURES),('with_segment',routing.FEATURES+['segment_name'])]:
            t,v,z=[with_segment(x,known) for x in (train,val,test)]
            bundle=gold.fit(t,v,method='cat',columns=columns,iterations=240,depth=6,text=False)
            path=out/f'fold{fold}_{arm}.joblib';joblib.dump({'bundle':bundle,'known_segments':sorted(known)},path,compress=3)
            q=gold.predict(z,bundle)
            loaded=joblib.load(path)
            np.testing.assert_allclose(q,gold.predict(with_segment(test,set(loaded['known_segments'])),loaded['bundle']))
            assert np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all()
            q[~can.to_numpy()]=np.nan
            p=test[['source','id','group','mode','unit','tax','city_resolved','profession_resolved','segment_key','segment_status','y']].copy()
            p[Q]=q;p['arm']=arm;p['fold']=fold;predictions.append(p)
        folds.append({'fold':fold,'train_n':len(train),'validation_n':len(val),'test_n':len(test),'unknown_test_n':int(test.segment_status.eq('unknown').sum())})
    p=pd.concat(predictions,ignore_index=True)
    for arm,part in p.groupby('arm'):
        assert not part.duplicated(['source','id']).any()
    a=p[p.arm.eq('without_segment')].set_index(['source','id']).sort_index()
    b=p[p.arm.eq('with_segment')].set_index(['source','id']).sort_index()
    assert a.index.equals(b.index) and a.y.equals(b.y)
    assert a.p50.notna().equals(b.p50.notna())
    summary=[]
    for arm,part in p.groupby('arm'):
        scopes=[('all',part)]+[(s,part[part.segment_status.eq(s)]) for s in ['supported','rare','unknown']]
        for scope,frame in scopes:
            record=metrics(frame);record.pop('mae',None) # native units must not be added as RUB.
            summary.append({'arm':arm,'scope':scope,**record})
    by_segment=[]
    for key,part in p.groupby(['arm','mode','unit','tax','segment_key','segment_status'],dropna=False):
        by_segment.append(dict(zip(['arm','mode','unit','tax','segment_key','segment_status'],key))|metrics(part))
    by_context=[dict(zip(['arm','mode','unit','tax'],key))|metrics(part) for key,part in p.groupby(['arm','mode','unit','tax'])]
    p.to_csv(out/'predictions.csv',index=False);pd.DataFrame(splits).to_csv(out/'split_ids.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'comparison_metrics.csv',index=False);pd.DataFrame(by_segment).to_csv(out/'segment_metrics.csv',index=False)
    pd.DataFrame(by_context).to_csv(out/'metrics_by_context.csv',index=False)
    compare=pd.DataFrame(by_segment)
    keys=['mode','unit','tax','segment_key','segment_status']
    compare[compare.arm.eq('without_segment')].merge(compare[compare.arm.eq('with_segment')],on=keys,suffixes=('_without','_with'),validate='one_to_one').to_csv(out/'paired_by_segment.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
    interval=bootstrap_delta(p,'without_segment','with_segment');safe_json(out/'paired_uncertainty.json',interval)
    passport={'experiment_kind':'segment_name_feature','experiment_id':out.name,'dataset_sha256':DATA_SHA,'code_sha256':digest(__file__),
              'protocol':json.loads((out/'protocol.json').read_text()),'folds':folds,'metrics':summary,'paired_uncertainty':interval,
              'python':platform.python_version(),'source_hashes':{f:digest(ROOT/f) for f in ['ML/salary_gold.py','ML/salary_routing.py','ML/run_salary_routing.py']}}
    safe_json(out/'experiment.json',passport)
    return pd.DataFrame(summary),passport


def normalize_city(value):
    return re.sub(r'\s+',' ',str(value)).strip().casefold().replace('ё','е')


def city_reference(cities):
    path=CITY_OUT/'city_reference.csv'
    if digest(path)!=CITY_SHA: raise ValueError('Pinned city reference SHA differs')
    reference=pd.read_csv(path,dtype=str,keep_default_na=False)
    name=reference.city.copy()
    for value,kind in [('region','region_type'),('area','area_type'),('settlement','settlement_type')]:
        name=name.mask(name.eq('') & reference[kind].eq('г'),reference[value])
    reference['key']=name.map(normalize_city)
    unique=reference[reference.key.ne('') & ~reference.key.duplicated(keep=False)].set_index('key')
    result=pd.DataFrame({'city_resolved':sorted(set(cities))})
    keys=result.city_resolved.map(normalize_city)
    result['population']=pd.to_numeric(keys.map(unique.population),errors='coerce')
    result['population_group']=np.select([result.population.lt(100000),result.population.ge(1000000),result.population.notna()],['small','large','middle'],default='unknown')
    result['match_status']=np.where(result.population.notna(),'unique_exact_name','unmatched_or_ambiguous')
    return result


def empirical(train,test,fields,*,mean=False,min_n=5,min_groups=3):
    records=[]
    lookup={}
    for key,block in train.groupby(fields,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        if len(block)>=min_n and block.group.nunique()>=min_groups:
            lookup[key]=(block.y.quantile([.25,.5,.75]).to_numpy(float),float(block.y.mean()),len(block),block.group.nunique())
    for row in test[fields].itertuples(index=False,name=None):
        item=lookup.get(tuple(row))
        if item is None:records.append([np.nan]*4+[0,0])
        else:
            q,avg,n,g=item
            records.append([*q,avg if mean else q[1],n,g])
    return pd.DataFrame(records,index=test.index,columns=[*Q,'point','donor_n','donor_groups'])


def run_city(rows=None):
    out=CITY_OUT;out.mkdir(parents=True,exist_ok=True)
    rows=prepare() if rows is None else rows
    pool=rows.loc[valid(rows)&rows['mode'].eq('ordinary')&rows.unit.eq('shift')&rows.tax.eq('net')].copy()
    reference=city_reference(pool.city_resolved);reference.to_csv(out/'city_mapping.csv',index=False)
    pool=pool.merge(reference,on='city_resolved',validate='many_to_one')
    pool['submarket']=pool[['График','Занятость']].fillna('').astype(str).agg(' | '.join,axis=1)
    pool[['source','id','group','city_resolved','profession_resolved','submarket','population','population_group','y','evaluation_fold']].to_csv(out/'input.csv',index=False)
    arms={'split_submarket':['city_resolved','profession_resolved','submarket'],'pooled_profession':['city_resolved','profession_resolved'],
          'city_median':['city_resolved'],'city_mean':['city_resolved']}
    predictions=[];splits=[]
    for fold in range(3):
        train,val,test=runner.split_fold(pool,fold)
        assert set(train.group).isdisjoint(test.group) and set(train.group).isdisjoint(val.group) and set(val.group).isdisjoint(test.group)
        for part,frame in [('train',train),('validation',val),('test',test)]:
            splits.extend({'fold':fold,'part':part,'source':r.source,'id':r.id,'group':r.group} for r in frame.itertuples())
        for arm,fields in arms.items():
            z=test[['source','id','group','city_resolved','profession_resolved','population_group','submarket','y']].copy()
            estimate=empirical(train,test,fields,mean=arm=='city_mean')
            z=z.join(estimate);z['fold']=fold;z['arm']=arm;predictions.append(z)
    p=pd.concat(predictions,ignore_index=True)
    summary=[]
    for arm,part in p.groupby('arm'):
        for group in ['small','large','middle','unknown']:
            frame=part[part.population_group.eq(group)]
            summary.append({'arm':arm,'population_group':group,**metrics(frame,point='point')})
    paired=[]
    for group in ['small','large','middle','unknown']:
        for left,right in [('split_submarket','pooled_profession'),('pooled_profession','city_median'),('pooled_profession','city_mean')]:
            a=p[p.arm.eq(left)&p.population_group.eq(group)].set_index(['source','id']).sort_index()
            b=p[p.arm.eq(right)&p.population_group.eq(group)].set_index(['source','id']).sort_index()
            assert a.index.equals(b.index)
            common=a.point.notna()&b.point.notna()
            row={'population_group':group,'baseline':left,'variant':right,'test_n':len(a),'common_n':int(common.sum()),'common_groups':a.loc[common].group.nunique()}
            if common.any():
                row.update(mae_baseline=float((a.loc[common].point-a.loc[common].y).abs().mean()),mae_variant=float((b.loc[common].point-b.loc[common].y).abs().mean()))
            paired.append(row)
    p.to_csv(out/'predictions.csv',index=False);pd.DataFrame(splits).to_csv(out/'split_ids.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'comparison_metrics.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_metrics.csv',index=False)
    counts=pool.groupby(['population_group','city_resolved','profession_resolved'],dropna=False).agg(vacancies=('id','size'),source_groups=('group','nunique')).reset_index()
    counts.to_csv(out/'support_by_city_profession.csv',index=False)
    passport={'experiment_kind':'city_pooling','experiment_id':out.name,'dataset_sha256':DATA_SHA,'code_sha256':digest(__file__),'city_reference_sha256':CITY_SHA,
              'protocol':json.loads((out/'protocol.json').read_text()),'n_input':len(pool),'metrics':summary,'paired':paired,
              'population_group_counts':pool.population_group.value_counts().to_dict()}
    safe_json(out/'experiment.json',passport)
    return pd.DataFrame(summary),passport


if __name__=='__main__':
    rows=prepare()
    print(run_feature(rows)[0].to_string(index=False),flush=True)
    print(run_city(rows)[0].to_string(index=False),flush=True)
