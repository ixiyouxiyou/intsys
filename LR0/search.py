from __future__ import annotations
import json,random
from pathlib import Path
import numpy as np, torch, optuna, mlflow, yaml
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from train import make_model,ROOT

def objective(trial):
 cfg=yaml.safe_load((ROOT/'configs/base.yaml').read_text(encoding='utf-8-sig'))
 cfg['model']={'n_layers':trial.suggest_int('n_layers',1,3),'hidden':trial.suggest_int('hidden',32,512,log=True),'dropout':trial.suggest_float('dropout',0,.5)}
 cfg['train'].update({'lr':trial.suggest_float('lr',1e-4,1e-1,log=True),'weight_decay':trial.suggest_float('weight_decay',1e-6,1e-2,log=True),'batch_size':trial.suggest_categorical('batch_size',[32,64,128]),'epochs':30})
 seed=0;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.use_deterministic_algorithms(True);torch.set_num_threads(1)
 split=json.loads((ROOT/'data/split.json').read_text(encoding='utf-8'));X,y=load_digits(return_X_y=True);X=X.astype('float32')/16;y=y.astype('int64')
 ds=TensorDataset(torch.from_numpy(X[split['train']]),torch.from_numpy(y[split['train']]))
 loader=DataLoader(ds,batch_size=cfg['train']['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed))
 model=make_model(cfg);opt=torch.optim.Adam(model.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay']);lossfn=nn.CrossEntropyLoss()
 xv=torch.from_numpy(X[split['val']]);yv=torch.from_numpy(y[split['val']])
 with mlflow.start_run(run_name=f"trial-{trial.number}",nested=True):
  mlflow.log_params({**trial.params,'seed':seed,'epochs':30})
  for epoch in range(1,31):
   model.train()
   for xb,yb in loader:
    opt.zero_grad(set_to_none=True);loss=lossfn(model(xb),yb);loss.backward();opt.step()
   model.eval()
   with torch.no_grad(): acc=float((model(xv).argmax(1)==yv).float().mean().item())
   mlflow.log_metric('val_acc',acc,step=epoch);trial.report(acc,epoch)
   if trial.should_prune():
    mlflow.set_tag('state','PRUNED');raise optuna.TrialPruned()
  mlflow.set_tag('state','COMPLETE');return acc

def main():
 ap=__import__('argparse').ArgumentParser();ap.add_argument('--n-trials',type=int,default=40);a=ap.parse_args()
 uri=f"sqlite:///{(ROOT/'optuna.db').as_posix()}";mlflow.set_tracking_uri(f"sqlite:///{(ROOT/'mlflow.db').as_posix()}");mlflow.set_experiment('lr0')
 study=optuna.create_study(study_name='lr0_search',storage=uri,load_if_exists=True,direction='maximize',sampler=optuna.samplers.TPESampler(seed=42),pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=5))
 target=min(40,a.n_trials);remaining=max(0,target-len(study.trials))
 with mlflow.start_run(run_name='lr0_search'):
  if remaining:study.optimize(objective,n_trials=remaining)
 if study.best_trial:
  p=study.best_params;cfg=yaml.safe_load((ROOT/'configs/base.yaml').read_text(encoding='utf-8-sig'));cfg['model'].update({k:p[k] for k in ('n_layers','hidden','dropout')});cfg['train'].update({k:p[k] for k in ('lr','weight_decay','batch_size')});(ROOT/'configs/best.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
  (ROOT/'search_summary.json').write_text(json.dumps({'study':'lr0_search','total_trials':len(study.trials),'states':{s.name:sum(t.state==s for t in study.trials) for s in optuna.trial.TrialState},'best_trial':study.best_trial.number,'best_value':study.best_value,'best_params':study.best_params},indent=2),encoding='utf-8')
 print(json.dumps({'total_trials':len(study.trials),'best_trial':study.best_trial.number,'best_value':study.best_value},ensure_ascii=False))
if __name__=='__main__':main()
