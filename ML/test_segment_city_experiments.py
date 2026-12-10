"""Contracts for salary-free segment naming and training-only empirical forecasts."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import segment_city_experiments as e


class ResearchTests(unittest.TestCase):
    # Value: protects=metrics use finite forecasts and the declared point with explicit empty coverage;
    # fails_when=abstentions enter error averages or mean forecasts are scored as medians;
    # why_new=existing tests inspect forecasts but never score controlled inputs;
    # seam=none; no_claim=model generalization beyond these numeric fixtures.
    def test_metrics_finite_point_and_empty(self):
        rows=pd.DataFrame(dict(y=[100.,200.,300.],p25=[80.,150.,np.nan],
            p50=[100.,200.,np.nan],p75=[120.,250.,np.nan],point=[110.,180.,np.nan],
            group=['a','b','c'],city_resolved=['X','X','Y']))
        result=e.metrics(rows,point='point')
        self.assertEqual((result['available_n'],result['predicted_n']),(3,2))
        self.assertAlmostEqual(result['forecast_coverage'],2/3)
        self.assertEqual((result['source_groups'],result['cities']),(2,1))
        self.assertEqual(result['mae'],15.)
        self.assertAlmostEqual(result['mape_pct'],10.)
        self.assertAlmostEqual(result['relative_pinball'],.0375)
        self.assertEqual(result['interval_coverage'],1.)
        self.assertEqual(e.metrics(rows)['mae'],0.)
        missing=e.metrics(rows.iloc[2:],point='point')
        self.assertEqual(missing['forecast_coverage'],0.)
        self.assertNotIn('mae',missing)
        empty=e.metrics(rows.iloc[:0],point='point')
        self.assertIsNone(empty['forecast_coverage'])
        self.assertEqual(empty['predicted_n'],0)

    # Value: protects=paired uncertainty matches IDs and resamples source groups with an explicit low-support result;
    # fails_when=row order changes pairs or singleton support emits a confidence interval;
    # why_new=saved-artifact checks do not exercise bootstrap inference;
    # seam=none; no_claim=uncertainty from retraining models or future periods.
    def test_bootstrap_pairs_ids_and_handles_low_support(self):
        a=pd.DataFrame(dict(source=['s']*3,id=['1','2','3'],group=['a','a','b'],
            y=[100.,200.,100.],p50=[100.,200.,100.],arm=['without']*3))
        b=a.assign(p50=[110.,220.,110.],arm='with').iloc[::-1]
        result=e.bootstrap_delta(pd.concat([a,b]),'without','with')
        self.assertEqual((result['paired_n'],result['source_groups']),(3,2))
        self.assertAlmostEqual(result['delta'],.1)
        np.testing.assert_allclose(result['ci95'],[.1,.1])
        self.assertEqual(result['resamples'],2000)
        singleton=e.bootstrap_delta(pd.concat([a.iloc[:2],b[b.id.isin(['1','2'])]]),'without','with')
        self.assertEqual(singleton,{'paired_n':2,'source_groups':1,'ci95':None})
        absent=e.bootstrap_delta(pd.concat([a,b.assign(p50=np.nan)]),'without','with')
        self.assertEqual(absent,{'paired_n':0,'source_groups':0,'ci95':None})

    # Value: protects=inference name independent of target/raw salary filters;
    # fails_when=salary or raw segments influences name; why_new=new ablation input;
    # seam=none; no_claim=human correctness of profession metadata.
    def test_name_ignores_salary_and_maps_unknown(self):
        d=pd.DataFrame(dict(mode=['ordinary','ordinary'],unit=['shift']*2,tax=['net']*2,
            profession_resolved=['Кассир','Грузчик'],city_resolved=['Москва','Рязань'],
            salary_raw=['3000₽','4000₽'],segments=['от50000','от60000'],y=[3000,4000]))
        a=e.segment_names(d)
        changed=d.assign(y=999999,salary_raw='999999₽',segments='other')
        pd.testing.assert_series_equal(a,e.segment_names(changed))
        known={a.iloc[0]};z=e.with_segment(d,known)
        self.assertEqual(z.segment_name.tolist(),[a.iloc[0],e.UNKNOWN])
        self.assertNotIn('segment_name',d)

    # Value: protects=empirical support independent row/group minima and train-only mean;
    # fails_when=either guard bypasses or test targets affect donor estimate;
    # why_new=city pooling estimator; seam=none.
    def test_empirical_training_only_and_thresholds(self):
        train=pd.DataFrame(dict(city_resolved=['X']*5,group=['a','a','b','b','c'],y=[100,200,300,400,1000]))
        test=pd.DataFrame(dict(city_resolved=['X','Y'],y=[999999,999999]))
        a=e.empirical(train,test,['city_resolved'],mean=True)
        np.testing.assert_allclose(a.loc[0,e.Q].to_numpy(float),[200,300,400])
        self.assertEqual(a.loc[0,'point'],400)
        self.assertTrue(np.isnan(a.loc[1,'point']))
        self.assertTrue(e.empirical(train,test,['city_resolved'],min_n=6).point.isna().all())
        self.assertTrue(e.empirical(train,test,['city_resolved'],min_groups=4).point.isna().all())
        pd.testing.assert_frame_equal(a,e.empirical(train,test.assign(y=1),['city_resolved'],mean=True))

    # Value: protects=city populations, federal-city schema, unmatched remains unknown;
    # fails_when=Moscow is silently unknown or ambiguous names assigned small;
    # why_new=external reference projection; seam=none.
    def test_population_mapping_contract(self):
        m=e.city_reference(['Москва','Санкт-Петербург','Клин','Несуществующий город']).set_index('city_resolved')
        self.assertEqual(m.loc['Москва','population_group'],'large')
        self.assertEqual(m.loc['Санкт-Петербург','population_group'],'large')
        self.assertEqual(m.loc['Клин','population_group'],'small')
        self.assertEqual(m.loc['Несуществующий город','population_group'],'unknown')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'city_reference.csv').write_text('different')
            with patch.object(e,'CITY_OUT',p):
                with self.assertRaisesRegex(ValueError,'SHA differs'):e.city_reference(['Москва'])

    # Value: protects=saved identical paired IDs and explicit source-group holdout;
    # fails_when=arms differ, leakage appears, or heldout status mapping changes;
    # why_new=real artifacts from new research; seam=none; no_claim=fresh Run All.
    def test_saved_artifacts(self):
        p=pd.read_csv(e.FEATURE_OUT/'predictions.csv',dtype={'id':str})
        a=p[p.arm.eq('without_segment')].sort_values(['source','id'])
        b=p[p.arm.eq('with_segment')].sort_values(['source','id'])
        self.assertEqual(a.id.tolist(),b.id.tolist())
        np.testing.assert_allclose(a.y,b.y)
        self.assertEqual(a.p50.notna().tolist(),b.p50.notna().tolist())
        for out in [e.FEATURE_OUT,e.CITY_OUT]:
            s=pd.read_csv(out/'split_ids.csv',dtype={'id':str})
            for fold,x in s.groupby('fold'):
                groups={part:set(z.group) for part,z in x.groupby('part')}
                self.assertTrue(groups['train'].isdisjoint(groups['validation']))
                self.assertTrue(groups['train'].isdisjoint(groups['test']))
                self.assertTrue(groups['validation'].isdisjoint(groups['test']))
        for arm,z in p.groupby('arm'):
            q=z[e.Q].dropna().to_numpy(float)
            self.assertTrue(np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all())

if __name__=='__main__':unittest.main()
