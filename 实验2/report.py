import json,statistics
from pathlib import Path
ROOT=Path(__file__).parent
def main():
 rs=[]
 for p in (ROOT/'runs').glob('*/results.jsonl'):
  mp=p.parent/'metadata.json'
  if not mp.exists():continue
  m=json.loads(mp.read_text(encoding='utf-8'))
  if m.get('status')!='completed' or m.get('role')!='final_dev':continue
  rs.extend(json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip())
 lines=['# LR2 自动汇总','','最终 dev 系列只包括 role=final_dev 的结果；pilot 已在 metadata 中注明并排除。输入预算按 Qwen2.5 chat template 逐条校验为 ≤2048，生成上限128 tokens。','', '| 模式 | n | Accuracy | SUPPORT recall | CONTRADICT recall | NOINFO recall | 解析成功率 | citation correctness | 证据完整传入 | median generation s | median prompt tokens |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 modes=['llm_only','rag_k1','rag_k3','rag_k5','oracle']
 for mode in modes:
  g=[r for r in rs if r['mode']==mode];acc=sum(r['correct'] for r in g)/max(1,len(g));rec=[]
  for y in ['SUPPORT','CONTRADICT','NOINFO']:
   z=[r for r in g if r['gold_label']==y];rec.append(sum(r['correct'] for r in z)/max(1,len(z)))
  qp=[r for r in g if r['gold_label'] in ('SUPPORT','CONTRADICT')]
  lines.append(f"| {mode} | {len(g)} | {acc:.3f} | {rec[0]:.3f} | {rec[1]:.3f} | {rec[2]:.3f} | {sum(r['parse_status'] in ('ok','normalized_empty_doc_id') for r in g)/max(1,len(g)):.3f} | {sum(r['citation_correct'] for r in g)/max(1,len(g)):.3f} | {sum(r['evidence_covered'] for r in qp)/max(1,len(qp)):.3f} | {statistics.median(r['generation_s'] for r in g) if g else 0:.3f} | {statistics.median(r['prompt_tokens'] for r in g) if g else 0:.0f} |")
 lines+=['','## 配对转换','','| 对比 | 修正 | 退化 | 两边正确 | 两边错误 |','|---|---:|---:|---:|---:|']
 by={(r['claim_id'],r['mode']):r for r in rs}
 for a,b in [('llm_only','rag_k3'),('rag_k1','rag_k3'),('rag_k3','rag_k5')]:
  pairs=[(by[(cid,a)]['correct'],by[(cid,b)]['correct']) for cid in set(r['claim_id'] for r in rs) if (cid,a) in by and (cid,b) in by]
  lines.append(f"| {a} → {b} | {sum(not x and y for x,y in pairs)} | {sum(x and not y for x,y in pairs)} | {sum(x and y for x,y in pairs)} | {sum(not x and not y for x,y in pairs)} |")
 lines+=['','Oracle 只运行在60条有证据的 SUPPORT/CONTRADICT 样本上。以下只在这同一批样本比较，避免把 oracle 的结果与90条总体准确率直接对照。','']
 for mode in ['llm_only','rag_k3','oracle']:
  g=[r for r in rs if r['mode']==mode and r['gold_label'] in ('SUPPORT','CONTRADICT')];lines.append(f"- {mode} positive-only accuracy: {sum(r['correct'] for r in g)/max(1,len(g)):.3f} ({sum(r['correct'] for r in g)}/{len(g)})")
 lines+=['','## 检索与上下文','','| k | Q+ n | Hit@k | Recall@k | MRR@k | evidence coverage | mean passed docs | mean prompt tokens |','|---:|---:|---:|---:|---:|---:|---:|---:|']
 for k in (1,3,5):
  g=[r for r in rs if r['mode']==f'rag_k{k}' and r['gold_label'] in ('SUPPORT','CONTRADICT')];hits=[];recalls=[];rr=[]
  for r in g:
   gold={int(x) for x in r['gold_evidence']};ranked=[x['doc_id'] for x in r['retrieval_top5'][:k]];hit=bool(set(ranked)&gold);hits.append(hit);relevant=set(ranked)&gold;recalls.append(len(relevant)/max(1,len(gold)));rr.append(next((1/(i+1) for i,x in enumerate(ranked) if x in gold),0))
  allmode=[r for r in rs if r['mode']==f'rag_k{k}'];positive=[r for r in allmode if r['gold_label'] in ('SUPPORT','CONTRADICT')];lines.append(f"| {k} | {len(g)} | {sum(hits)/max(1,len(hits)):.3f} | {statistics.mean(recalls) if recalls else 0:.3f} | {statistics.mean(rr) if rr else 0:.3f} | {sum(r['evidence_covered'] for r in positive)/max(1,len(positive)):.3f} | {statistics.mean(len(r['passed_evidence']) for r in allmode) if allmode else 0:.2f} | {statistics.mean(r['prompt_tokens'] for r in allmode) if allmode else 0:.1f} |")
 (ROOT/'report'/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(ROOT/'report'/'tables.md')
if __name__=='__main__':main()
