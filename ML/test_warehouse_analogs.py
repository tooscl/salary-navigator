"""Independent checks of donor leakage, paired evaluation, and task ambiguity."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json
import warehouse_analog_comparison as experiment
import pandas as pd
import numpy as np
from warehouse_analog_comparison import predict_analogs,evaluate,duties,title_role


class AnalogTests(unittest.TestCase):
    def test_entire_employer_held_out(self):
        d=pd.DataFrame({'id':['1','2','3','4','5'],'source_group':['a','a','b','c','d'],
          'placement_city':['X']*5,'salary_shape':['exact']*5,'role_title':['loading']*5,
          'role_actual':['loading']*5,'target_shift_net':[100,10000,300,400,500]})
        p=predict_analogs(d,'role_title',3,2).set_index('id')
        self.assertEqual(p.loc['1','prediction'],400)
        self.assertEqual(p.loc['1','donor_ids'],'3|4|5')
        changed=d.copy();changed.loc[changed.source_group.eq('a'),'target_shift_net']=999999
        q=predict_analogs(changed,'role_title',3,2).set_index('id')
        self.assertEqual(p.loc['1','prediction'],q.loc['1','prediction'])
        _,metrics=evaluate(d,3,2)
        self.assertEqual(metrics.iloc[0].mae_title,metrics.iloc[0].mae_actual)

    def test_minimum_and_context(self):
        d=pd.DataFrame({'id':['1','2'],'source_group':['a','b'],'placement_city':['X','Y'],
          'salary_shape':['exact']*2,'role_title':['packing']*2,'role_actual':['packing']*2,
          'target_shift_net':[100,500]})
        p=predict_analogs(d,'role_actual',1,1)
        self.assertTrue(p.prediction.isna().all())
        d['placement_city']='X';d.loc[1,'salary_shape']='from'
        self.assertTrue(predict_analogs(d,'role_actual',1,1).prediction.isna().all())

    def test_mixed_and_negated_duties(self):
        self.assertEqual(set(duties('Обязанности: погрузка и упаковка товара.')),{'loading','packing'})
        self.assertNotIn('loading',duties('Без погрузки, только упаковка'))
        self.assertEqual(title_role('Грузчик-комплектовщик'),'')
        self.assertIn('picking',duties('Сборка книжной продукции по накладной'))
        self.assertNotIn('loading',duties('Водитель погрузчика на складе'))

    def test_saved_results_reconcile(self):
        from warehouse_analog_comparison import OUT
        p=pd.read_csv(OUT/'predictions.csv',dtype={'id_title':str,'id_actual':str})
        m=pd.read_csv(OUT/'role_comparison.csv')
        self.assertEqual(p.id_title.tolist(),p.id_actual.tolist())
        for r in m.itertuples():
            g=p[(p.role_actual_title==r.role)&p.common]
            self.assertEqual(len(g),r.n_common)
            if len(g):
                self.assertAlmostEqual((g.prediction_title-g.y_title).abs().mean(),r.mae_title)
                self.assertAlmostEqual((g.prediction_actual-g.y_title).abs().mean(),r.mae_actual)


    # Value: protects=pinned-source and eligibility/pay target contracts;
    # fails_when=snapshot guard or any selection exclusion is removed;
    # why_new=existing tests never load annotation/source fixtures; seam=none;
    # no_claim=human correctness of source annotations.
    def test_selection_snapshot_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); source=base/'source.csv'
            raw=[]; ready=[]
            for i in range(12):
                raw.append(dict(id=str(i),title='Грузчик',description='Склад: погрузка товара',
                    profession='Фильтр поиска',city_resolved='X',График='',Занятость=''))
                ready.append(dict(id=str(i),salary_after_candidate='3000 руб за смену на руки',
                    salary_before='3000 руб за смену на руки',after_reasons='',source_dependence_group='g'+str(i),
                    employer_observed='E',shift_hours_for_pavel_strict='',source_url='fixture'))
            ready[1]['salary_after_candidate']='3000–5000 руб за смену на руки'
            ready[2]['salary_after_candidate']='от 3000 руб за смену на руки'
            raw[3]['description']='Стройка: погрузка товара'
            raw[4]['title']='Грузчик-комплектовщик'
            raw[5]['description']='Склад: погрузка и упаковка товара'
            ready[6]['after_reasons']='piecework_context'
            ready[7]['source_dependence_group']=''
            raw[8]['city_resolved']=''
            ready[9]['salary_after_candidate']='3000 руб за месяц на руки'
            ready[10]['salary_after_candidate']='3000 руб за смену до вычета налогов'
            raw[11]['title']='Без названия';raw[11]['description']='Склад: работа'
            mixed_phrases=['грузо-погрузочные работы','работа грузчиком по цехам',
                'погрузо-разгрузочные работы','погрузочно-разгрузочные работы',
                'разгрузо-погрузочные работы','отбор товара по заданию с помощью ТСД из ячеек',
                'комплектовка товаров','собирать заказы с помощью ТСД',
                'разгружать и загружать автомобили','выгрузка полутуш из фур',
                'комплектовать заказы']
            for i,phrase in enumerate(mixed_phrases,12):
                raw.append({**raw[0],'id':str(i),'description':'Склад: упаковка коробок, '+phrase})
                ready.append({**ready[0],'id':str(i),'source_dependence_group':'g'+str(i)})
            i=str(len(raw))
            raw.append({**raw[0],'id':i,'description':'Склад: собирать заказы и упаковывать косметику'})
            ready.append({**ready[0],'id':i,'source_dependence_group':'g'+i})
            pd.DataFrame(raw).to_csv(source,index=False)
            pd.DataFrame(ready).to_csv(base/'vacancies_decisions.csv',index=False)
            with patch.multiple(experiment,SOURCE=source,BASE=base,EXPECTED_SHA=experiment.sha(source)):
                audit=experiment.build_input().set_index('id')
                self.assertEqual(set(audit.index[audit.eligible]),{'0','1','2'})
                self.assertEqual(audit.loc['1','target_shift_net'],4000)
                self.assertEqual(audit.loc['2','target_shift_net'],3000)
                self.assertEqual(audit.loc['2','salary_shape'],'from')
                self.assertNotIn('9',audit.index);self.assertNotIn('10',audit.index)
                for i in range(12,13+len(mixed_phrases)):
                    self.assertFalse(audit.loc[str(i),'eligible'])
                    self.assertIn('duty_role_missing_or_mixed',audit.loc[str(i),'exclusion_reason'])
                for key,reason in [('3','warehouse_not_supported'),('4','title_role_missing'),
                    ('5','duty_role_missing'),('6','annotation_conflict'),('7','employer_proxy_missing'),
                    ('8','placement_city_missing'),('11','duty_role_missing')]:
                    self.assertIn(reason,audit.loc[key,'exclusion_reason'])
                    self.assertTrue(pd.isna(audit.loc[key,'target_shift_net']))
                source.write_text(source.read_text()+'\n')
                with self.assertRaisesRegex(ValueError,'SHA differs'):experiment.build_input()

    # Value: protects=independent support thresholds and distribution outputs;
    # fails_when=either threshold is bypassed or quantiles/status change;
    # why_new=context-mismatch tests do not isolate support rules; seam=none;
    # no_claim=empirical salary accuracy.
    def test_support_thresholds_independent(self):
        d=pd.DataFrame(dict(id=['1','2','3','4'],source_group=['a','b','b','c'],
            placement_city=['X']*4,salary_shape=['exact']*4,role_title=['loading']*4,
            role_actual=['loading']*4,target_shift_net=[100,200,400,800]))
        for n,g in [(4,2),(3,3)]:
            r=predict_analogs(d,'role_actual',n,g).iloc[0]
            self.assertTrue(pd.isna(r.prediction));self.assertEqual(r.status,'insufficient_analogs')
        r=predict_analogs(d,'role_actual',3,2).iloc[0]
        self.assertEqual((r.p25,r.prediction,r.p75),(300,400,600))
        self.assertEqual((r.donor_n,r.donor_groups,r.status),(3,2,'predicted'))

    # Value: protects=paired intersection metrics and explicit empty-role outcomes;
    # fails_when=arms score different ID sets or empty roles acquire a winner;
    # why_new=existing evaluation fixture uses identical groupings; seam=none;
    # no_claim=population generalization.
    def test_asymmetric_pairing_and_empty_evaluation(self):
        d=pd.DataFrame(dict(id=['1','2','3','4'],source_group=['a','b','c','d'],
            placement_city=['X']*4,salary_shape=['exact']*4,
            role_title=['loading']*3+['packing'],role_actual=['loading']*4,
            target_shift_net=[100,200,300,1000]))
        paired,m=evaluate(d,2,1);r=m.iloc[0]
        self.assertEqual((r.n_title,r.n_actual,r.n_common),(3,4,3))
        self.assertEqual(set(paired.loc[paired.common,'id_title']),{'1','2','3'})
        self.assertAlmostEqual(r.mae_title,100)
        self.assertAlmostEqual(r.mae_actual,400/3)
        self.assertAlmostEqual(r.mape_title,(1.5+0+.5)/3*100)
        self.assertAlmostEqual(r.mape_actual,(2+.5+1/3)/3*100)
        self.assertEqual(r.conclusion,'title_lower_mae')
        swapped=d.rename(columns={'role_title':'role_actual','role_actual':'role_title'})
        self.assertEqual(evaluate(swapped,2,1)[1].iloc[0].conclusion,'actual_lower_mae')
        for empty in [d.iloc[:0],d.iloc[:1]]:
            _,metrics=evaluate(empty,2,1)
            self.assertTrue(metrics.mae_title.isna().all())
            self.assertTrue(metrics.mae_actual.isna().all())
            self.assertEqual(set(metrics.conclusion),{'no_common_predictions'})

    # Value: protects=experiment artifact consistency and empty-input failure;
    # fails_when=slices hashes manifest or report cease matching experiment outputs;
    # why_new=saved-file reconciliation does not execute the builder; seam=none;
    # no_claim=source annotation accuracy (fixture replaces input selection).
    def test_experiment_artifact_contract(self):
        d=pd.DataFrame(dict(id=['1','2','3','4','5','6','7','8'],source_group=list('abcdefgh'),
            placement_city=['X']*8,salary_shape=['exact']*4+['from']*4,
            role_title=['loading']*8,role_actual=['loading']*8,
            target_shift_net=[100,200,300,400,1000,2000,3000,4000],eligible=[True]*8))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/'metrics.csv').write_text('obsolete')
            with patch.object(experiment,'OUT',out),patch.object(experiment,'build_input',return_value=d):
                metrics,passport=experiment.run_experiment()
                self.assertFalse((out/'metrics.csv').exists())
                self.assertEqual((passport['n_eligible'],passport['n_closed'],passport['n_lower_bounds']),(8,4,4))
                self.assertEqual(passport['input_sha256'],experiment.sha(out/'input.csv'))
                self.assertEqual(passport['validation']['no_self_or_employer_leakage_checks'],16)
                saved=json.loads((out/'experiment.json').read_text())
                self.assertEqual(saved,passport)
                self.assertEqual(len(pd.read_csv(out/'minimum_support_sensitivity.csv')),12)
                self.assertEqual(pd.read_csv(out/'closed_rate_metrics.csv').iloc[0].n_eligible,4)
                self.assertEqual(pd.read_csv(out/'lower_bound_metrics.csv').iloc[0].n_eligible,4)
                self.assertIn('Общий тест',(out/'REPORT.md').read_text())
                self.assertEqual(len(pd.read_csv(out/'predictions.csv')),8)
            with patch.object(experiment,'OUT',out),patch.object(experiment,'build_input',return_value=d.iloc[:0]):
                with self.assertRaisesRegex(ValueError,'No eligible rows'):experiment.run_experiment()

    # Value: protects=analog journal routing and omission when no analogs exist;
    # fails_when=passport is archived or loses its report/metric links;
    # why_new=no existing render_index test covers analog passports; seam=none;
    # no_claim=remote link availability.
    def test_index_routes_analog_passport(self):
        from update_experiment_index import render_index
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            empty=render_index(root,sources=[])
            self.assertNotIn('## Подбор аналогов на складской вахте',empty)
            directory=root/'fixture_analogs';directory.mkdir()
            (directory/'experiment.json').write_text(json.dumps(dict(experiment_kind='warehouse_analogs',n_eligible=7)))
            rendered=render_index(root,sources=[])
            section=rendered.split('## Подбор аналогов на складской вахте')[1].split('## Архивные исследования')[0]
            for target in ['REPORT.md','experiment.json','role_comparison.csv','closed_rate_metrics.csv']:
                self.assertIn('fixture_analogs/'+target,section)
            self.assertIn('Вакансий: 7',section)
            self.assertNotIn('fixture_analogs',rendered.split('## Архивные исследования')[1])


if __name__=='__main__':unittest.main()
