from __future__ import annotations
import json,time,hashlib,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
ROOT=Path(__file__).parent; E2=ROOT.parent/'实验2'; sys.path.insert(0,str(E2)); import run_rag as rag
MODEL=rag.MODEL;BASE=rag.BASE
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 split=sys.argv[1] if len(sys.argv)>1 else 'dev';commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()
 if subprocess.run(['git','status','--porcelain'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip():raise SystemExit('Generation requires a clean Git worktree')
 if split=='dev':modes=['rrf','rrf_ce'];rank_path=ROOT/'runs'/'retrieval-dev'/'rankings.jsonl'
 else:
  selection=json.loads((ROOT/'selection.json').read_text(encoding='utf-8'));modes=['dense',selection['selected']];rank_path=ROOT/'runs'/'retrieval-holdout'/'rankings.jsonl'
 ranked={}
 for r in map(json.loads,rank_path.read_text(encoding='utf-8').splitlines()):ranked.setdefault(r['claim_id'],{})[r['variant']]=r
 D=E2/'data';claims={x['id']:x for x in map(json.loads,(D/'claims_dev.jsonl').read_text(encoding='utf-8').splitlines())}; split_file='claims_dev_split.jsonl' if split=='dev' else 'claims_holdout.jsonl'; items=[json.loads(x) for x in (D/split_file).read_text(encoding='utf-8').splitlines()];docs={int(x['doc_id']):x for x in map(json.loads,(D/'corpus.jsonl').read_text(encoding='utf-8').splitlines())}
 tok=AutoTokenizer.from_pretrained(rag.TOK_REPO,revision=rag.TOK_REV);client=OpenAI(base_url=BASE,api_key='ollama',timeout=300);rid=f'lr3-generation-{split}-{datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")}';out=ROOT/'runs'/rid;out.mkdir(parents=True)
 meta={'run_id':rid,'split':split,'modes':modes,'commit':commit,'selection_sha256':sha(ROOT/'selection.json') if split=='holdout' else None,'model':MODEL,'model_digest':'48b5c57de40c','endpoint':BASE,'temperature':0,'context_budget_tokens':rag.BUDGET,'max_output_tokens':128,'status':'running','records':0,'started_utc':datetime.now(timezone.utc).isoformat()};(out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');rows=[]
 def persist():
  (out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8');meta['records']=len(rows);(out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 for item in items:
  c=claims[item['id']];q=c['claim'];gold={int(did):[sorted(set(e['sentences'])) for e in evs if e.get('label')==item['label']] for did,evs in c.get('evidence',{}).items()};gold={k:v for k,v in gold.items() if v}
  for mode in modes:
   search_mode='dense' if mode=='dense' else mode; top=ranked[item['id']][search_mode]['ranked_ids'][:3];prompt,passed,n=rag.pack(tok,q,top,docs,'rag_k3');t=time.perf_counter();res=client.chat.completions.create(model=MODEL,messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=128,response_format=rag.SCHEMA);elapsed=time.perf_counter()-t;raw=res.choices[0].message.content or '';parsed=None;status='ok'
   try:
    parsed=json.loads(raw);label=parsed['label'];did=parsed['doc_id'];sent=parsed['sentences'];
    if did=='':did=None;status='normalized_empty_doc_id'
    if label not in rag.LABELS or (did is None and sent) or (did is not None and (str(did) not in {str(x['doc_id']) for x in passed} or any(int(i) not in next(x['sentences'] for x in passed if str(x['doc_id'])==str(did)) for i in sent))):status='invalid_reference'
   except Exception:status='invalid_json';label='INVALID';did=None;sent=[]
   valid=status in ('ok','normalized_empty_doc_id');covered=False
   for gd,sets in gold.items():
    got=next((set(x['sentences']) for x in passed if x['doc_id']==gd),set());covered|=any(set(x).issubset(got) for x in sets)
   citation=bool(did is not None and valid and label==item['label'] and any(int(did)==gd and any(set(x).issubset(set(sent)) for x in sets) for gd,sets in gold.items()))
   rows.append({'claim_id':item['id'],'mode':mode,'gold_label':item['label'],'pred_label':label,'correct':valid and label==item['label'],'parse_status':status,'gold_evidence':gold,'retrieved_top20':ranked[item['id']][search_mode]['ranked_ids'],'selected_doc_ids':top,'passed_evidence':passed,'evidence_covered':covered,'doc_id':did,'sentences':sent,'citation_correct':citation,'prompt_tokens':n,'prompt':prompt,'raw_answer':raw,'parsed_answer':parsed,'generation_s':elapsed,'usage':res.usage.model_dump() if res.usage else {}});persist()
 meta.update({'status':'completed','finished_utc':datetime.now(timezone.utc).isoformat()});persist();print(json.dumps({'run_id':rid,'records':len(rows)}))
if __name__=='__main__':main()
