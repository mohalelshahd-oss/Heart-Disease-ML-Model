"""Export the selected XGBoost notebook model for GitHub Pages."""
import json
import math
import re
from pathlib import Path
import joblib

root = Path(__file__).resolve().parent
art = root / 'artifacts'
info = joblib.load(art / 'model_info.joblib')
if info['best_model'] != 'XGBoost':
    raise ValueError('The Pages exporter expects XGBoost. Selected model: ' + info['best_model'])
pre = joblib.load(art / 'preprocessor.joblib')
scaler = joblib.load(art / 'fe_scaler.joblib')
model = joblib.load(art / 'models' / 'XGBoost.joblib').get_booster()
selected = info['selected_features']
def tree(node):
    if 'leaf' in node:
        return node['leaf']
    children = {c['nodeid']: c for c in node['children']}
    return [selected.index(node['split']), node['split_condition'],
            tree(children[node['yes']]), tree(children[node['no']])]
numeric_cols = ['BMI','PhysicalHealth','MentalHealth','SleepTime']
numeric_scaler = pre.named_transformers_['numeric']
numeric = {k: [float(c),float(s)] for k,c,s in zip(numeric_cols, numeric_scaler.center_, numeric_scaler.scale_)}
from features import FE_SCALE_COLS
engineered = {k: [float(c),float(s)] for k,c,s in zip(FE_SCALE_COLS, scaler.center_, scaler.scale_)}
base = float(json.loads(model.save_config())['learner']['learner_model_param']['base_score'])
schema = json.loads((root / 'model.json').read_text(encoding='utf-8'))['schema']
data = dict(schema=schema, threshold=float(info['threshold']), selected=selected,
    base=math.log(base / (1-base)), numeric=numeric, engineered=engineered,
    binary=['Smoking','AlcoholDrinking','Stroke','DiffWalking','PhysicalActivity','Asthma','KidneyDisease','SkinCancer'],
    age=['18-24','25-29','30-34','35-39','40-44','45-49','50-54','55-59','60-64','65-69','70-74','75-79','80 or older'],
    health=['Poor','Fair','Good','Very good','Excellent'],
    trees=[tree(json.loads(t)) for t in model.get_dump(dump_format='json')])
encoded = json.dumps(data, separators=(',', ':'))
(root / 'model.json').write_text(encoded, encoding='utf-8')
html = (root / 'index.html').read_text(encoding='utf-8')
start = html.index('function predictPages(') if 'function predictPages(' in html else html.index('function encode(')
end = html.index('const copy =', start)
html = html[:start] + (root / 'pages-model.js').read_text(encoding='utf-8') + '\nconst model = ' + encoded + ';\n' + html[end:]
html = html.replace('probability(encode(data,model.schema),model.weights)', 'predictPages(data,model)')
(root / 'index.html').write_text(html, encoding='utf-8')
print('Exported XGBoost to index.html and model.json')
