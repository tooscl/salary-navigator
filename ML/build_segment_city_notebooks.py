"""Generate and execute the two focused research notebooks in a clean kernel."""
from pathlib import Path
import json
import os
import sys
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
k=Path('/tmp/segment-city-jupyter/kernels/research');k.mkdir(parents=True,exist_ok=True)
(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Research','language':'python'}))
os.environ['JUPYTER_PATH']=str(k.parents[1])
for name,title,fn,out in [
 ('segment_name_feature','Название сегмента как признак','run_feature','2026-12-09_segment_name_feature'),
 ('city_pooling','Профессии и подрынки в городах разного размера','run_city','2026-12-09_city_pooling')]:
    n=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('# '+title+'\n\nФиксированный снимок и протокол до сравнения: ML/experiments/'+out+'/protocol.json. Суммы и исходные salary-фильтры не входят в название сегмента. Группы источников удерживаются целиком. Точные/закрытые суммы не подменяют нижние границы. Население — исторический вспомогательный справочник, не текущая официальная оценка.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport sys,json\nimport pandas as pd\nROOT=Path.cwd()\nif not (ROOT/'ML').exists():ROOT=ROOT.parent\nsys.path.insert(0,str(ROOT/'ML'))\nfrom segment_city_experiments import "+fn+"\nOUT=ROOT/'ML/experiments/"+out+"'\nprint(json.loads((OUT/'protocol.json').read_text()))"),
        nbformat.v4.new_code_cell('metrics, passport = '+fn+'()\ndisplay(metrics)\nprint("Все результаты сохранены:", OUT)'),
        nbformat.v4.new_code_cell("import subprocess\nchecks=subprocess.run([sys.executable,str(ROOT/'ML/test_segment_city_experiments.py'),'-v'],cwd=ROOT,capture_output=True,text=True)\nprint(checks.stdout+checks.stderr)\nassert checks.returncode==0\n" + ("print(passport['paired_uncertainty'])" if fn=='run_feature' else "display(pd.read_csv(OUT/'paired_metrics.csv'))\nprint(passport['population_group_counts'])")),
        nbformat.v4.new_markdown_cell('## Интерпретация\n\nУменьшение ошибки рассматривается вместе с охватом прогнозов и покрытием интервала. Пустое пересечение прогнозов не доказывает равенство моделей. Малые выборки и операционные proxy сохраняются как ограничения; автоматической замены рабочей модели нет.')],metadata={'kernelspec':{'name':'python3','display_name':'Python3','language':'python'}})
    NotebookClient(n,timeout=300,kernel_name='research',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.validate(n);nbformat.write(n,ROOT/'ML'/f'{name}.ipynb')
    cells=[c for c in n.cells if c.cell_type=='code'];proof={'run_all_completed':True,'executed_code_cells':len(cells),'execution_counts':[c.execution_count for c in cells],'errors':sum(o.output_type=='error' for c in cells for o in c.outputs),'python':sys.executable}
    (ROOT/'ML/experiments'/out/'run_all_validation.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(name,proof,flush=True)
