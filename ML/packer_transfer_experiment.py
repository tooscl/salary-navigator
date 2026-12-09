"""One-change transfer experiment on the existing prepared warehouse slices."""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys
import joblib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ML'))
import salary_gold as gold

RUN = '2026-12-08_packer_transfer'
OUT = ROOT / 'ML/experiments' / RUN
ANNOTATION_COMMIT = '0ffa297b8765a05f9afb137ea7a98f9d4f7cb0cd'
ANNOTATION_PATH = 'Analytics/vahta_task_readiness_20261124/inputs/warehouse_selected453.csv'
ANNOTATION_SHA = 'dd70f3208433757536bb2212e3bbd771b345a2ac88409cb1f7b00c7b967b0dc7'
DATA_SHA = 'a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs():
    OUT.mkdir(parents=True, exist_ok=True)
    # Ship the exact prepared slice so a clone need not fetch the old PR branch.
    annotation = (OUT / 'warehouse_selected453.csv').read_bytes()
    if sha(annotation) != ANNOTATION_SHA:
        raise ValueError('Pinned annotation SHA differs')
    raw_path = ROOT / 'Data/dataset/vacancies.csv'
    if not raw_path.exists():
        subprocess.run([sys.executable, str(ROOT / 'utils/build_dataset.py'), '--materialize'], cwd=ROOT, check=True)
    if sha(raw_path.read_bytes()) != DATA_SHA:
        raise ValueError('Pinned dataset SHA differs')
    raw = pd.read_csv(raw_path, dtype={'id': str}, keep_default_na=False, low_memory=False)
    prepared = pd.read_csv(OUT / 'warehouse_selected453.csv', dtype={'id': str}, keep_default_na=False)
    selected = prepared[prepared.segment_role.isin(['picking', 'packing']) & prepared.label_shape.isin(['exact', 'range'])]
    d = selected.merge(raw, on='id', validate='one_to_one')
    d['label'] = (pd.to_numeric(d.y_floor_net_shift_rub) + pd.to_numeric(d.y_upper_net_shift_rub, errors='coerce')) / 2
    # Exact labels may leave upper empty in other revisions; never infer a range endpoint.
    exact = d.label_shape.eq('exact')
    d.loc[exact, 'label'] = pd.to_numeric(d.loc[exact, 'y_floor_net_shift_rub'])
    if d.label.isna().any() or (d.label <= 0).any():
        raise ValueError('Missing or invalid point target')
    d['group'] = d.split_group
    d['profession_resolved'] = d.segment_role.map({'picking': 'Комплектовщик', 'packing': 'Упаковщик'})
    d['unit'], d['tax'] = 'shift', 'net'
    d = d.sort_values('id').reset_index(drop=True)
    return d, sha(annotation)


def score(y, q):
    error = y[:, None] - q
    return {'mae': float(np.abs(error[:, 1]).mean()),
            'mape_pct': float((np.abs(error[:, 1]) / y).mean() * 100),
            'pinball': float(np.maximum(gold.ALPHAS * error, (gold.ALPHAS - 1) * error).mean()),
            'interval_coverage': float(((y >= q[:, 0]) & (y <= q[:, 2])).mean())}


def run():
    d, annotation_sha = load_inputs()
    picking = d[d.segment_role.eq('picking')].copy()
    packing = d[d.segment_role.eq('packing')].copy()
    predictions, folds, splits = [], [], []
    for fold, (development_idx, test_idx) in enumerate(GroupKFold(n_splits=3).split(picking, groups=picking.group)):
        development, test = picking.iloc[development_idx], picking.iloc[test_idx]
        groups = sorted(development.group.unique(), key=lambda g: sha(f'42:{fold}:{g}'.encode()))
        validation_groups = set(groups[:max(2, round(len(groups) * .2))])
        validation = development[development.group.isin(validation_groups)]
        train = development[~development.group.isin(validation_groups)]
        additions = packing[packing.group.isin(train.group)]
        train_groups = set(train.group)
        assert train_groups.isdisjoint(validation.group) and train_groups.isdisjoint(test.group)
        assert set(validation.group).isdisjoint(test.group)
        assert set(additions.group) <= train_groups
        assert set(additions.id).isdisjoint(set(test.id) | set(validation.id) | set(train.id))
        folds.append({'fold': fold, 'train_picking': len(train), 'validation_picking': len(validation),
                      'test_picking': len(test), 'added_packing': len(additions),
                      'added_groups': additions.group.nunique(), 'test_groups': test.group.nunique()})
        for part, frame in [('train_picking', train), ('validation_picking', validation),
                            ('test_picking', test), ('added_packing', additions)]:
            splits.extend({'fold': fold, 'part': part, 'id': r.id, 'group': r.group} for r in frame.itertuples())
        fold_result = test[['id', 'group', 'label', 'label_shape']].copy()
        fold_result['fold'] = fold
        for arm, learning in [('baseline', train), ('with_packing', pd.concat([train, additions]))]:
            bundle = gold.fit(learning, validation, method='cat', columns=gold.CHEWBY,
                              iterations=250, depth=6, text=False)
            model_path = OUT / f'fold{fold}_{arm}.joblib'
            joblib.dump(bundle, model_path, compress=3)
            q = gold.predict(test, bundle)
            np.testing.assert_allclose(q, gold.predict(test, joblib.load(model_path)))
            if q.shape != (len(test), 3) or not np.isfinite(q).all():
                raise ValueError('Incomplete test predictions')
            for i, quantile in enumerate(['p25', 'p50', 'p75']):
                fold_result[f'{arm}_{quantile}'] = q[:, i]
        predictions.append(fold_result)
    result = pd.concat(predictions).sort_values('id').reset_index(drop=True)
    assert result.id.is_unique and set(result.id) == set(picking.id)
    metrics = []
    for arm in ['baseline', 'with_packing']:
        q = result[[f'{arm}_{q}' for q in ['p25', 'p50', 'p75']]].to_numpy()
        metrics.append({'arm': arm, 'test_n': len(result), 'test_groups': result.group.nunique(),
                        **score(result.label.to_numpy(), q)})
    m = pd.DataFrame(metrics)
    # Resample whole held-out source groups, keeping both arms paired.
    result['mae_delta'] = ((result.label - result.with_packing_p50).abs()
                           - (result.label - result.baseline_p50).abs())
    grouped = result.groupby('group').mae_delta.agg(['sum', 'count'])
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(grouped), size=(2000, len(grouped)))
    boot = grouped['sum'].to_numpy()[draws].sum(axis=1) / grouped['count'].to_numpy()[draws].sum(axis=1)
    interval = {'metric': 'MAE with_packing minus baseline, RUB/shift',
                'point': float(result.mae_delta.mean()),
                'ci95_low': float(np.quantile(boot, .025)), 'ci95_high': float(np.quantile(boot, .975)),
                'replicates': 2000, 'resampling_unit': 'held-out source group', 'seed': 42}
    (OUT / 'paired_mae_uncertainty.json').write_text(json.dumps(interval, ensure_ascii=False, indent=2) + '\n')
    result.to_csv(OUT / 'predictions.csv', index=False)
    pd.DataFrame(folds).to_csv(OUT / 'folds.csv', index=False)
    pd.DataFrame(splits).to_csv(OUT / 'split_ids.csv', index=False)
    m.to_csv(OUT / 'paired_metrics.csv', index=False)
    d.to_csv(OUT / 'input.csv', index=False)
    passport = {'experiment_id': RUN, 'experiment_kind': 'packer_transfer',
                'task_url': 'https://buildin.ai/1f836c84-f673-4642-b899-2f5b8640e300',
                'dataset_sha256': DATA_SHA, 'annotation_commit': ANNOTATION_COMMIT,
                'annotation_path': ANNOTATION_PATH, 'annotation_sha256': annotation_sha,
                'picking_n': len(picking), 'packing_pool_n': len(packing),
                'test_ids_identical': True, 'split': '3-fold source-group OOF with nested validation',
                'change': 'add packing rows whose source groups occur in the picking training partition only',
                'shared_implementation': 'ML/salary_gold.py:fit,predict; CHEWBY; CatBoost 250 iterations depth 6; no text',
                'code_sha256': sha(Path(__file__).read_bytes()),
                'python': platform.python_version(), 'pandas': pd.__version__,
                'checkout_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'test_ids_sha256': sha('\n'.join(result.id.astype(str)).encode()),
                'shared_code_sha256': {name: sha((ROOT / name).read_bytes()) for name in
                                       ['ML/salary_gold.py', 'ML/experiments/expiriemnts.py', 'utils/delete_salary.py']},
                'folds': folds, 'metrics': metrics, 'paired_mae_uncertainty': interval,
                'assumptions': ['Prepared keyword roles and source groups are operational proxies, not independent human labels or legal employer IDs.',
                                'Card-declared shift and explicit net tax are accepted unless the existing annotation found a contradiction.',
                                'Closed ranges use midpoints; lower bounds are excluded from this point-target experiment.',
                                'Placement city and declared conditions are proxies; actual workload is not fully controlled.',
                                'Small held-out groups and historical snapshot limit generalization. No fresh-period test exists here.']}
    (OUT / 'experiment.json').write_text(json.dumps(passport, ensure_ascii=False, indent=2) + '\n')
    base, variant = metrics
    lines = ['# Добавление упаковщиков к обучению комплектовщиков', '',
             '[Задача Buildin](https://buildin.ai/1f836c84-f673-4642-b899-2f5b8640e300) · '
             '[Run All](../../packer_transfer.ipynb) · [Паспорт](experiment.json)', '',
             '## Вывод', '',
             f"На одинаковых {len(result)} тестовых комплектовщиках из {result.group.nunique()} групп источников "
             f"MAE изменилась с {base['mae']:.2f} до {variant['mae']:.2f} ₽/смену. "
             f"Разница: {interval['point']:.2f} ₽; 95% интервал при парном пересэмплировании групп "
             f"[{interval['ci95_low']:.2f}; {interval['ci95_high']:.2f}] ₽.", '',
             'Интервал и малый размер среза нужно учитывать вместе с точечной оценкой. '
             'Этот исторический эксперимент не является проверкой на новом периоде и не даёт '
             'оснований автоматически менять рабочую модель.', '',
             '## Как сравнивали', '',
             'Использованы готовые непересекающиеся срезы: 37 комплектовщиков и 64 упаковщика '
             'с точной суммой или закрытой вилкой за смену на руки. Три внешних фолда удерживают '
             'целые группы источников; validation выделяется только внутри остальных групп. '
             'Упаковщики добавляются только из групп, представленных в train комплектовщиков. '
             'Новые параметры по тесту не подбирались. Оба варианта используют fit/predict из '
             'salary_gold.py, CHEWBY, CatBoost 250 итераций и глубину 6, без текста. '
             'Изменяется только состав обучения. Каждая тестовая вакансия оценивается один раз в каждой модели.', '',
             '```text', pd.DataFrame(folds).to_string(index=False), '```', '',
             '```text', m.to_string(index=False), '```', '',
             '## Допущения для обсуждения', '', *['- ' + a for a in passport['assumptions']], '',
             '## Артефакты и воспроизведение', '',
             '`python -m pip install -r ML/requirements-packer-transfer.txt`; '
             'затем Run All в ноутбуке. Точная копия готовой разметки из Git-коммита '
             '0ffa297b8765a05f9afb137ea7a98f9d4f7cb0cd включена в пакет; '
             'разметка и датасет проверяются по SHA-256.', '',
             '[Метрики](paired_metrics.csv) · [Фолды и число добавленных строк](folds.csv) · '
             '[Разбиение по ID](split_ids.csv) · [Парные прогнозы](predictions.csv) · '
             '[Неопределённость MAE](paired_mae_uncertainty.json) · [Вход](input.csv)']
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n')
    return m, passport


if __name__ == '__main__':
    print(run()[0].to_string(index=False))
