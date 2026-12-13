from __future__ import annotations
import json,math,statistics
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import mlflow
ROOT=Path(__file__).parent

def rows():
 out=[]
 for p in (ROOT/'runs').glob('*/results.jsonl'):
  meta_path=p.parent/'metadata.json'
  if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8')).get('role')=='calibration':continue
  for line in p.read_text(encoding='utf-8').splitlines():
   if line.strip():
    r=json.loads(line);r['run_id']=p.parent.name;out.append(r)
 return out
def p90(xs):return float(np.percentile(xs,90)) if xs else float('nan')
def main():
 rs=rows(); figs=ROOT/'report/figures';figs.mkdir(parents=True,exist_ok=True);lines=['# LR1 自动汇总','']
 e1=[r for r in rs if r.get('series')=='exp1'];lines+=['## 输入长度与 TTFT','', '| 请求 token | n | median TTFT s | min–max s | prefill tokens/s |','|---:|---:|---:|---:|---:|']
 med=[];lens=[]
 for n in sorted(set(r['requested_prompt_tokens'] for r in e1)):
  x=[r for r in e1 if r['requested_prompt_tokens']==n and r.get('ttft_s') is not None];tt=[r['ttft_s'] for r in x];m=statistics.median(tt) if tt else float('nan');actual=statistics.median([r.get('prompt_tokens') or n for r in x]) if x else n;rate=actual/m if m and m>0 else 0
  lines.append(f'| {n} | {len(x)} | {m:.3f} | {min(tt):.3f}–{max(tt):.3f} | {rate:.1f} |');lens.append(n);med.append(m)
 if med:
  plt.figure();plt.plot(lens,med,'o-');plt.xscale('log',base=2);plt.xlabel('requested prompt tokens');plt.ylabel('median TTFT (s)');plt.grid(True);plt.tight_layout();plt.savefig(figs/'exp1_ttft.png',dpi=160);plt.close()
 e2=[r for r in rs if r.get('series')=='exp2'];lines+=['','## 输出长度与生成速度','','| max output | n | median actual tokens | median total s | median TPOT ms |','|---:|---:|---:|---:|---:|']
 xs=[];ys=[]
 for n in sorted(set(r['requested_output_tokens'] for r in e2)):
  g=[r for r in e2 if r['requested_output_tokens']==n];tok=[r.get('completion_tokens') or 0 for r in g];tt=[r['total_s'] for r in g];tpot=[(r['total_s']-(r['ttft_s'] or 0))/max(1,(r.get('completion_tokens') or 1)-1)*1000 for r in g]
  lines.append(f'| {n} | {len(g)} | {statistics.median(tok) if tok else 0:.1f} | {statistics.median(tt) if tt else 0:.3f} | {statistics.median(tpot) if tpot else 0:.1f} |')
  xs.extend(tok);ys.extend(tt)
 if len(xs)>1:
  slope,intercept=np.polyfit(xs,ys,1);lines+=['',f'OLS total_time = {intercept:.3f} + {slope:.6f} * actual_output_tokens; slope={slope*1000:.1f} ms/token.']
  plt.figure();plt.scatter(xs,ys,s=18);plt.plot([0,max(xs)],[intercept,intercept+slope*max(xs)]);plt.xlabel('actual output tokens');plt.ylabel('total time (s)');plt.grid(True);plt.tight_layout();plt.savefig(figs/'exp2_output_time.png',dpi=160);plt.close()
 cache=[r for r in rs if r.get('series')=='cache'];lines+=['','## Prefix cache','','| repeat | TTFT s |','|---:|---:|']
 for r in sorted(cache,key=lambda r:r['repeat']):lines.append(f"| {r['repeat']} | {r.get('ttft_s',float('nan')):.3f} |")
 load=[r for r in rs if r.get('series')=='load'];levels=sorted(set(r['clients'] for r in load));lines+=['','## 并发负载（goodput SLA: p90 TTFT ≤2 s, median TPOT ≤100 ms）','','| clients | n | req/s | output tok/s | p90 TTFT s | median TPOT ms | goodput % |','|---:|---:|---:|---:|---:|---:|---:|']
 lat=[];thr=[]
 for c in levels:
  g=[r for r in load if r['clients']==c];wall=max((r.get('level_wall_s',0) or 0) for r in g);out=sum(r.get('completion_tokens') or 0 for r in g);tt=[r.get('ttft_s') for r in g if r.get('ttft_s') is not None];tp=[((r['total_s']-r['ttft_s'])/max(1,(r.get('completion_tokens') or 1)-1))*1000 for r in g if r.get('ttft_s') is not None];good=sum(1 for r in g if r.get('ttft_s',999)<=2 and ((r['total_s']-r['ttft_s'])/max(1,(r.get('completion_tokens') or 1)-1))*1000<=100)
  rps=len(g)/wall if wall else 0;tps=out/wall if wall else 0
  lines.append(f'| {c} | {len(g)} | {rps:.3f} | {tps:.1f} | {p90(tt):.3f} | {statistics.median(tp) if tp else 0:.1f} | {100*good/len(g) if g else 0:.1f} |');lat.append(p90(tt));thr.append(tps)
 if levels:
  plt.figure();plt.plot(thr,lat,'o-');plt.xlabel('output tokens/s');plt.ylabel('p90 TTFT (s)');plt.grid(True);plt.tight_layout();plt.savefig(figs/'exp3_load.png',dpi=160);plt.close()
 (ROOT/'report/tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(ROOT/'report/tables.md')
if __name__=='__main__':main()

