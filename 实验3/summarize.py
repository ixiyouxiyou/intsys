import json,statistics
from pathlib import Path
ROOT=Path(__file__).parent
def load(split):
 p=ROOT/'runs'/f'retrieval-{split}'/'rankings.jsonl'
 return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def metrics(rows):
 return {'hit3':statistics.mean(r['hit3'] for r in rows) if rows else 0,'recall3':statistics.mean(r['recall3'] for r in rows) if rows else 0,'mrr3':statistics.mean(r['mrr3'] for r in rows) if rows else 0,'recall20':statistics.mean(r['recall20'] for r in rows) if rows else 0}
def answers(split):
 out=[]
 for p in (ROOT/'runs').glob(f'lr3-generation-{split}-*/results.jsonl'):
  mp=p.parent/'metadata.json';meta=json.loads(mp.read_text(encoding='utf-8'))
  if meta.get('status')=='completed':
   for l in p.read_text(encoding='utf-8').splitlines():
    if not l.strip():continue
    r=json.loads(l);parsed=r.get('parsed_answer') or {}
    if parsed.get('doc_id')=='' and parsed.get('sentences')==[]:
     r['doc_id']=None;r['parse_status']='normalized_empty_doc_id';r['correct']=r.get('pred_label')==r.get('gold_label')
    out.append(r)
 return out
def main():
 lines=['# LR3 自动汇总','','搜索指标只在 SUPPORT/CONTRADICT 样本计分。模型选择规则按运行前 README 固定：BM25、RRF、RRF+CE 中 dev MRR@3 最大；并列先比较 Recall@3，再选更简单方案。','', '| split | variant | Q+ n | Hit@3 | Recall@3 | MRR@3 | Recall@20 | median search ms |','|---|---|---:|---:|---:|---:|---:|---:|']
 allrows={}
 for split in ['dev','holdout']:
  try:rr=load(split)
  except FileNotFoundError:continue
  allrows[split]=rr
  for v in ['dense','bm25','rrf','rrf_ce']:
   g=[r for r in rr if r['variant']==v and r['label'] in ('SUPPORT','CONTRADICT')];m=metrics(g);times=[]
   for r in g:
    t=r['times_s'];times.append(t['query_encode']+t['dense_search'] if v=='dense' else t['bm25'] if v=='bm25' else t['query_encode']+t['dense_search']+t['bm25']+t['rrf']+(t['rerank'] if v=='rrf_ce' else 0))
   lines.append(f"| {split} | {v} | {len(g)} | {m['hit3']:.3f} | {m['recall3']:.3f} | {m['mrr3']:.3f} | {m['recall20']:.3f} | {1000*statistics.median(times) if times else 0:.2f} |")
 if 'dev' in allrows:
  rows=allrows['dev'];by={(r['claim_id'],r['variant']):r for r in rows}; lines+=['','## Dense 与 BM25 的互补性（dev Q+）','','| 深度 | both | only dense | only BM25 | neither | RRF keeps found evidence@3 |','|---:|---:|---:|---:|---:|---:|']
  qids=sorted({r['claim_id'] for r in rows if r['label'] in ('SUPPORT','CONTRADICT')})
  for k in (3,20):
   both=onlyd=onlyb=neither=kept=0
   for q in qids:
    d=by[(q,'dense')]['gold_ids'];dr=by[(q,'dense')]['ranked_ids'][:k];br=by[(q,'bm25')]['ranked_ids'][:k];r=by[(q,'rrf')]['ranked_ids'][:k]
    dh=bool(set(d)&set(dr));bh=bool(set(d)&set(br));both+=dh and bh;onlyd+=dh and not bh;onlyb+=bh and not dh;neither+=not dh and not bh;kept+=bool(set(d)&set(r))
   lines.append(f'| {k} | {both} | {onlyd} | {onlyb} | {neither} | {kept}/{len(qids)} |')
  # Verify LR2's dense top-3 feed agrees exactly with this top-3 baseline.
  lr2runs=ROOT.parent/'实验2'/'runs';dense_answers={}
  for p in lr2runs.glob('lr2-dev-*/results.jsonl'):
   mp=p.parent/'metadata.json';meta=json.loads(mp.read_text(encoding='utf-8')) if mp.exists() else {}
   if meta.get('role')!='final_dev':continue
   for l in p.read_text(encoding='utf-8').splitlines():
    x=json.loads(l)
    if x['mode']=='rag_k3':dense_answers[x['claim_id']]=x['selected_doc_ids']
  matches=sum(dense_answers.get(q)==by[(q,'dense')]['ranked_ids'][:3] for q in dense_answers if (q,'dense') in by)
  lines+=['',f"LR2 与 LR3 Dense top-3 对齐检查：{matches}/{len(dense_answers)}。"]
 # Answer quality; reuse LR2's frozen Dense k=3 responses on dev.
 e2=ROOT.parent/'实验2'/'runs';dense=[]
 for p in e2.glob('lr2-dev-*/results.jsonl'):
  mp=p.parent/'metadata.json';meta=json.loads(mp.read_text(encoding='utf-8'))
  if meta.get('role')!='final_dev' or meta.get('status')!='completed':continue
  dense.extend({'claim_id':r['claim_id'],'mode':'dense','gold_label':r['gold_label'],'correct':r['correct'],'citation_correct':r['citation_correct'],'evidence_covered':r['evidence_covered'],'generation_s':r['generation_s'],'parse_status':r['parse_status']} for r in (json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()) if r['mode']=='rag_k3')
 all_answers={'dev':dense+answers('dev'),'holdout':answers('holdout')}
 lines+=['','## 端到端答案质量','','| split | variant | n | accuracy | SUPPORT recall | CONTRADICT recall | NOINFO recall | parse success | citation correct | evidence coverage | median generation s |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for split,ars in all_answers.items():
  for variant in sorted({r['mode'] for r in ars}):
   g=[r for r in ars if r['mode']==variant];rec=[]
   for label in ('SUPPORT','CONTRADICT','NOINFO'):
    z=[r for r in g if r['gold_label']==label];rec.append(sum(r['correct'] for r in z)/max(1,len(z)))
   parse_ok=sum(r.get('parse_status') in ('ok','normalized_empty_doc_id') for r in g)/max(1,len(g))
   lines.append(f"| {split} | {variant} | {len(g)} | {sum(r['correct'] for r in g)/max(1,len(g)):.3f} | {rec[0]:.3f} | {rec[1]:.3f} | {rec[2]:.3f} | {parse_ok:.3f} | {sum(r['citation_correct'] for r in g)/max(1,len(g)):.3f} | {sum(r['evidence_covered'] for r in g)/max(1,len(g)):.3f} | {statistics.median(r['generation_s'] for r in g) if g else 0:.3f} |")
 lines+=['','## 端到端配对变化','','| comparison | fixed | regressed | both correct | both wrong |','|---|---:|---:|---:|---:|']
 for split,left,right in [('dev','dense','rrf_ce'),('holdout','dense',json.loads((ROOT/'selection.json').read_text(encoding='utf-8'))['selected'] if (ROOT/'selection.json').exists() else 'rrf_ce')]:
  ars=all_answers[split];by={(r['claim_id'],r['mode']):r for r in ars};pairs=[(by[(cid,left)]['correct'],by[(cid,right)]['correct']) for cid in {r['claim_id'] for r in ars} if (cid,left) in by and (cid,right) in by]
  if pairs:lines.append(f"| {split}: {left} → {right} | {sum(not x and y for x,y in pairs)} | {sum(x and not y for x,y in pairs)} | {sum(x and y for x,y in pairs)} | {sum(not x and not y for x,y in pairs)} |")
 (ROOT/'report').mkdir(exist_ok=True);(ROOT/'report'/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(ROOT/'report'/'tables.md')
if __name__=='__main__':main()
