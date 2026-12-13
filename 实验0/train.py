from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import yaml
import mlflow
from sklearn.datasets import load_digits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
ROOT = Path(__file__).parent


def clean_git(allow_dirty):
    # Only emptiness matters. Git paths may use a different encoding from Windows.
    status = subprocess.run(['git', 'status', '--porcelain'],
                            cwd=ROOT.parent, capture_output=True, check=True).stdout.strip()
    if status and not allow_dirty:
        raise SystemExit(
            'Refusing formal run: git worktree is dirty. Commit inputs/code or pass --allow-dirty for debugging.')
    return status


def make_model(cfg):
    layers = []
    n = 64
    for _ in range(int(cfg['model']['n_layers'])):
        layers += [nn.Linear(n, int(cfg['model']['hidden'])), nn.ReLU()]
        if float(cfg['model']['dropout']):
            layers.append(nn.Dropout(float(cfg['model']['dropout'])))
        n = int(cfg['model']['hidden'])
    layers.append(nn.Linear(n, 10))
    return nn.Sequential(*layers)


def accuracy(y, p): return float(np.mean(y == p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/base.yaml')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--series', default='manual')
    ap.add_argument('--eval-test', action='store_true')
    ap.add_argument('--allow-dirty', action='store_true')
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT/args.config).read_text(encoding='utf-8-sig'))
    if float(cfg['train']['lr']) <= 0 or int(cfg['train']['batch_size']) < 1 or int(cfg['train']['epochs']) < 1:
        raise SystemExit('lr, batch_size and epochs must be positive')
    if args.seed is not None:
        cfg['seed'] = args.seed
    dirty = clean_git(args.allow_dirty)
    seed = int(cfg.get('seed', 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    threads = int(cfg.get('runtime', {}).get('num_threads', 1))
    torch.set_num_threads(threads)
    device = torch.device('cpu')
    split = json.loads((ROOT/'data/split.json').read_text(encoding='utf-8'))
    X, y = load_digits(return_X_y=True)
    X = (X.astype('float32')/16.0)
    y = y.astype('int64')
    tr = torch.utils.data.TensorDataset(torch.from_numpy(
        X[split['train']]), torch.from_numpy(y[split['train']]))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(tr, batch_size=int(
        cfg['train']['batch_size']), shuffle=True, generator=gen, num_workers=0)
    model = make_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(
        cfg['train']['lr']), weight_decay=float(cfg['train']['weight_decay']))
    loss_fn = nn.CrossEntropyLoss()
    Xv = torch.from_numpy(X[split['val']])
    yv = y[split['val']]
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    histories = []
    for epoch in range(1, int(cfg['train']['epochs'])+1):
        et = time.perf_counter()
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(Xv)
            vloss = float(loss_fn(logits, torch.from_numpy(yv)).item())
            pred = logits.argmax(1).numpy()
        histories.append({'epoch': epoch, 'val_acc': accuracy(
            yv, pred), 'val_loss': vloss, 'epoch_seconds': time.perf_counter()-et})
    run_id = f"{args.series}-seed{seed}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    out = ROOT/'runs'/run_id
    out.mkdir(parents=True, exist_ok=False)
    with (out/'history.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=histories[0].keys())
        w.writeheader()
        w.writerows(histories)
    model.eval()
    rows = []
    metrics = {}
    for part in (['val', 'test'] if args.eval_test else ['val']):
        idx = split[part]
        xx = torch.from_numpy(X[idx])
        yy = y[idx]
        with torch.no_grad():
            pp = model(xx).argmax(1).numpy()
        metrics[f'{part}_accuracy'] = accuracy(yy, pp)
        metrics[f'{part}_n'] = len(idx)
        for original, truth, pred in zip(idx, yy, pp):
            rows.append({'split': part, 'index': int(original), 'truth': int(
                truth), 'prediction': int(pred), 'correct': bool(truth == pred)})
    with (out/'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    # Metrics are re-derived from persisted predictions.
    for part in metrics.copy():
        if part.endswith('_accuracy'):
            name = part.split('_')[0]
            selected = [r for r in rows if r['split'] == name]
            metrics[part] = sum(r['correct'] for r in selected)/len(selected)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT.parent,
                            capture_output=True, text=True).stdout.strip()
    meta = {'run_id': run_id, 'work': 'LR0', 'series': args.series, 'seed': seed, 'status': 'completed', 'commit': commit, 'dirty': bool(dirty), 'started_utc': started.isoformat(), 'finished_utc': datetime.now(
        timezone.utc).isoformat(), 'python': sys.version, 'torch': torch.__version__, 'device': str(device), 'split_sha256': hashlib.sha256((ROOT/'data/split.json').read_bytes()).hexdigest(), 'elapsed_seconds': time.perf_counter()-t0}
    (out/'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT/'mlflow.db').as_posix()}")
    mlflow.set_experiment('lr0')
    with mlflow.start_run(run_name=run_id):
        mlflow.log_params({'seed': seed, 'series': args.series, 'lr': cfg['train']['lr'], 'batch_size': cfg['train']['batch_size'],
                          'hidden': cfg['model']['hidden'], 'n_layers': cfg['model']['n_layers'], 'dropout': cfg['model']['dropout']})
        mlflow.log_metrics(
            {k: v for k, v in metrics.items() if k.endswith('accuracy')})
        mlflow.set_tags({'commit': commit, 'work': 'LR0',
                        'series': args.series, 'status': 'completed'})
        mlflow.log_artifacts(str(out))
    print(json.dumps({'run_id': run_id, **metrics}, ensure_ascii=False))


if __name__ == '__main__':
    main()
