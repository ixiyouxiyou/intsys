import csv,json,subprocess,sys
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
ROOT=Path(__file__).parent.parent

def test_data_split_integrity():
 s=json.loads((ROOT/'data/split.json').read_text(encoding='utf-8'))
 assert (len(s['train']),len(s['val']),len(s['test']))==(1077,360,360)
 allidx=s['train']+s['val']+s['test'];assert len(set(allidx))==1797;assert set(allidx)==set(range(1797))

def test_predictions_recompute_metrics():
 runs=ROOT/'runs'
 run=next(p for p in runs.iterdir() if p.is_dir() and (p/'metrics.json').exists())
 rows=list(csv.DictReader((run/'predictions.csv').open(encoding='utf-8')));m=json.loads((run/'metrics.json').read_text(encoding='utf-8'))
 for part in ('val','test'):
  xs=[r for r in rows if r['split']==part]
  if xs: assert abs(sum(r['truth']==r['prediction'] for r in xs)/len(xs)-m[f'{part}_accuracy'])<1e-12

def test_invalid_learning_rate_rejected():
 cfg=(ROOT/'configs/base.yaml').read_text(encoding='utf-8-sig').replace('lr: 0.001','lr: -1')
 path=ROOT/'configs'/'_invalid-test.yaml';path.write_text(cfg,encoding='utf-8')
 try:
  r=subprocess.run([sys.executable,str(ROOT/'train.py'),'--config',str(path),'--allow-dirty'],cwd=ROOT,capture_output=True,text=True)
  assert r.returncode!=0 and 'must be positive' in r.stderr+r.stdout
 finally:path.unlink(missing_ok=True)

def test_dataset_scale_and_labels():
 X,y=load_digits(return_X_y=True);X=X.astype('float32')/16
 assert X.min()>=0 and X.max()<=1 and set(np.unique(y))==set(range(10))

def test_same_seed_runs_are_identical():
 runs=[]
 for d in (ROOT/'runs').iterdir():
  m=d/'metadata.json'; pred=d/'predictions.csv'
  if m.exists() and pred.exists():
   meta=json.loads(m.read_text(encoding='utf-8'))
   if meta.get('series')=='repro' and meta.get('seed')==0 and not meta.get('dirty'):runs.append(pred.read_bytes())
 assert len(runs)>=2
 assert all(x==runs[0] for x in runs[1:])

def test_dirty_tree_formal_run_rejected():
 marker=ROOT/'dirty_sentinel_for_test.tmp'; marker.write_text('dirty')
 try:
  r=subprocess.run([sys.executable,str(ROOT/'train.py'),'--config','configs/base.yaml'],cwd=ROOT,capture_output=True,text=True)
  assert r.returncode!=0 and 'dirty' in r.stderr+r.stdout
 finally:marker.unlink(missing_ok=True)


