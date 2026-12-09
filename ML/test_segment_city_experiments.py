"""Contracts for salary-free segment naming and training-only empirical forecasts."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import segment_city_experiments as e


class ResearchTests(unittest.TestCase):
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
