"""Build and execute the focused analog notebook in a clean kernel."""
from pathlib import Path
import json
import os
import sys
import nbformat as nbf
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
path=root/'ML/warehouse_role_analogs.ipynb'
cells=[
 nbf.v4.new_markdown_cell('# Подбор аналогов на складской вахте\n\n'
 'Задача: сравнить профессию в заголовке карточки и работу по описанию. '
 'Исходная готовая разметка закреплена хешами. Для окружения: pip install -r ML/requirements-warehouse-analogs.txt. Только ставки за смену на руки; '
 'однозначные текстовые роли. Это операционные метки, не ручная проверка обязанностей.'),
 nbf.v4.new_code_cell("from pathlib import Path\nimport sys, subprocess, json\nimport pandas as pd\nROOT = Path.cwd()\nif not (ROOT / 'ML').exists():\n    ROOT = ROOT.parent\nsys.path.insert(0, str(ROOT / 'ML'))\nif not (ROOT / 'Data/dataset/vacancies.csv').exists():\n    subprocess.run([sys.executable, str(ROOT/'utils/build_dataset.py'), '--materialize'], cwd=ROOT, check=True)\nfrom warehouse_analog_comparison import run_experiment, OUT\nprint('Минимум: 3 аналога и 2 другие группы источников. Контекст: город и форма ставки.')"),
 nbf.v4.new_markdown_cell('## Единое правило для двух вариантов\n\n'
 'Медиана аналогов; меняется только grouping_field: role_title или role_actual. '
 'Для каждой вакансии исключается вся её группа зависимости источника. '
 'При недостаточной опоре прогноз отсутствует, общая медиана не подставляется. '
 'MAE и MAPE сравниваются на пересечении ID, охват считается отдельно.'),
 nbf.v4.new_code_cell("metrics, passport = run_experiment()\nprint('Кандидатов со ставкой за смену на руки:', passport['n_source'])\nprint('Вакансий после отбора:', passport['n_eligible'])\nprint('Точные/закрытые:', passport['n_closed'], 'Нижние границы:', passport['n_lower_bounds'])\ndisplay(metrics)"),
 nbf.v4.new_markdown_cell('## Разделение форм оплаты\n\n'
 'Закрытые вилки представлены серединой. «От» оценивается как нижняя граница объявления, '
 'а не фактический заработок. Нулевой общий охват означает, что ошибку и победителя определить нельзя.'),
 nbf.v4.new_code_cell("print('Точные и закрытые ставки:')\ndisplay(pd.read_csv(OUT/'closed_rate_metrics.csv'))\nprint('Только нижние границы «от»:')\ndisplay(pd.read_csv(OUT/'lower_bound_metrics.csv'))\nprint('Чувствительность к минимуму аналогов:')\ndisplay(pd.read_csv(OUT/'minimum_support_sensitivity.csv'))"),
 nbf.v4.new_markdown_cell('## Допущения и границы результата'),
 nbf.v4.new_code_cell("for i, assumption in enumerate(passport['assumptions'], 1):\n    print(i, assumption)\nprint('Проверки отсутствия собственной вакансии и работодателя среди аналогов:', passport['validation'])"),
 nbf.v4.new_code_cell("tests = subprocess.run([sys.executable, str(ROOT/'ML/test_warehouse_analogs.py'), '-v'], cwd=ROOT, capture_output=True, text=True)\nprint(tests.stdout + tests.stderr)\nassert tests.returncode == 0\nsubprocess.run([sys.executable, str(ROOT/'ML/update_experiment_index.py')], cwd=ROOT, check=True)\nsubprocess.run([sys.executable, str(ROOT/'ML/update_experiment_index.py'), '--check'], cwd=ROOT, check=True)\nprint('Расчёты и проверки завершены; журнал обновлён.')"),
 nbf.v4.new_markdown_cell('## Интерпретация\n\n'
 'Выводы делаются отдельно по каждой роли и форме ставки. Меньшая ошибка на малом общем тесте '
 'не доказывает превосходство способа на рынке. Размер общего теста и число прогнозов каждого способа '
 'обязательны для чтения результата. Паспорт, таблицы и журнал лежат в ML/experiments/.')]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
kernel_root=Path('/tmp/warehouse-jupyter/kernels/warehouse')
kernel_root.mkdir(parents=True,exist_ok=True)
(kernel_root/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
 'display_name':'Warehouse experiment','language':'python','env':{'PYTHONPATH':os.environ.get('PYTHONPATH','')}}))
os.environ['JUPYTER_PATH']='/tmp/warehouse-jupyter'
NotebookClient(nb,timeout=300,kernel_name='warehouse',resources={'metadata':{'path':str(root)}}).execute()
nbf.validate(nb)
nbf.write(nb,path)
out=root/'ML/experiments/2026-12-03_warehouse_role_analogs'
code=[c for c in nb.cells if c.cell_type=='code']
proof={'run_all_completed':True,'executed_code_cells':len(code),
       'execution_counts':[c.execution_count for c in code],
       'errors':sum(o.output_type=='error' for c in code for o in c.outputs),
       'kernel_python':sys.executable}
(out/'run_all_validation.json').write_text(json.dumps(proof,indent=2)+'\n')
passport=json.loads((out/'experiment.json').read_text());passport['execution']=proof
(out/'experiment.json').write_text(json.dumps(passport,ensure_ascii=False,indent=2)+'\n')
print(proof)
