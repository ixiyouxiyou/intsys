from __future__ import annotations
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
import optuna
ROOT=Path(__file__).parent

def load_runs():
 out=[]
 for p in (ROOT/'runs').iterdir():
  f=p/'metrics.json';m=p/'metadata.json'
  if f.exists() and m.exists():
   meta=json.loads(m.read_text(encoding='utf-8'));meta.update(json.loads(f.read_text(encoding='utf-8')));meta['path']=p;out.append(meta)
 return out

def main():
 runs=load_runs();rep=ROOT/'report';fig=rep/'figures';fig.mkdir(parents=True,exist_ok=True)
 bases=sorted([r for r in runs if r['series']=='base_seeds'],key=lambda x:x['seed'])
 finals=[r for r in runs if r['series'] in ('final_base','final_best')]
 lines=['# LR0 结果汇总（从保存的 runs/ 与 optuna.db 生成）','']
 lines.append('## 基线 seed 系列');lines.append('');lines.append('| seed | val accuracy | run_id |');lines.append('|---:|---:|---|')
 for r in bases:lines.append(f"| {r['seed']} | {r['val_accuracy']:.4f} | {r['run_id']} |")
 if bases:
  vals=[r['val_accuracy'] for r in bases];lines += ['',f"n={len(vals)}, mean={sum(vals)/len(vals):.4f}, range={min(vals):.4f}–{max(vals):.4f}."]
  plt.figure();plt.plot([r['seed'] for r in bases],vals,'o-');plt.xlabel('seed');plt.ylabel('validation accuracy');plt.title('Base configuration across seeds');plt.grid(True);plt.tight_layout();plt.savefig(fig/'exp1_seed_variability.png',dpi=160);plt.close()
 try:
  study=optuna.load_study(study_name='lr0_search',storage=f"sqlite:///{(ROOT/'optuna.db').as_posix()}")
  states={s.name:sum(t.state==s for t in study.trials) for s in optuna.trial.TrialState}
  lines += ['', '## Optuna', '',f"Trials={len(study.trials)}; states={states}; best trial={study.best_trial.number}; best val={study.best_value:.4f}; parameters={study.best_params}."]
  ts=[t for t in study.trials if t.value is not None]
  if ts:
   plt.figure();plt.scatter([t.number for t in ts],[t.value for t in ts],s=20);plt.xlabel('trial');plt.ylabel('validation accuracy');plt.title('Optuna trials');plt.grid(True);plt.tight_layout();plt.savefig(fig/'exp2_trials.png',dpi=160);plt.close()
   try:
    imp=optuna.importance.get_param_importances(study);plt.figure();plt.barh(list(imp),list(imp.values()));plt.xlabel('importance');plt.tight_layout();plt.savefig(fig/'exp2_importance.png',dpi=160);plt.close()
   except Exception:pass
 except Exception as e:lines += ['',f'Optuna results not available yet: {e}']
 lines += ['', '## Final comparison', '', '| seed | base test | best test | delta (pp) |','|---:|---:|---:|---:|']
 group={}
 for r in finals:group.setdefault(r['seed'],{})['base' if r['series']=='final_base' else 'best']=r
 deltas=[]
 for seed,d in sorted(group.items()):
  b=d.get('base');w=d.get('best')
  if b and w:
   delta=(w.get('test_accuracy',0)-b.get('test_accuracy',0))*100;deltas.append(delta);lines.append(f"| {seed} | {b.get('test_accuracy',float('nan')):.4f} | {w.get('test_accuracy',float('nan')):.4f} | {delta:+.2f} |")
 if deltas:lines += ['',f"Median test difference: {sorted(deltas)[len(deltas)//2]:+.2f} pp."]
 (rep/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(rep/'tables.md')
if __name__=='__main__':main()

