from __future__ import annotations
import hashlib,json,time,uuid,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
ROOT=Path(__file__).parent; MODEL='qwen2.5-lab'; BASE='http://localhost:11434/v1'
TOK_REPO='Qwen/Qwen2.5-3B-Instruct'; TOK_REV='aa8e72537993ba99e69dfaafa59ed015b17504d1'; LABELS=['SUPPORT','CONTRADICT','NOINFO']; BUDGET=2048
INSTRUCT=(ROOT/'prompts'/'rag.txt').read_text(encoding='utf-8').strip(); ONLY=(ROOT/'prompts'/'llm_only.txt').read_text(encoding='utf-8').strip()
SCHEMA={'type':'json_schema','json_schema':{'name':'verdict','strict':True,'schema':{'type':'object','additionalProperties':False,'required':['label','doc_id','sentences'],'properties':{'label':{'type':'string','enum':LABELS},'doc_id':{'anyOf':[{'type':'string'},{'type':'null'}]},'sentences':{'type':'array','items':{'type':'integer'}}}}}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def count(tok,prompt):return len(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,return_dict=False))
def base_prompt(claim,context,mode):
 instruction=ONLY if mode=='llm_only' else INSTRUCT
 return f'{instruction}\nCLAIM: {claim}\nEVIDENCE:\n{context if context else "(No evidence supplied.)"}'
def pack(tok,claim,selected,docs,mode):
 chosen=[];included=[]
 for did in selected:
  d=docs[did]; header=f"[doc_id={did}] {d['title']}\n"; candidate='\n'.join(chosen+[header])
  if count(tok,base_prompt(claim,candidate,mode))>BUDGET:break
  chosen.append(header);included.append({'doc_id':did,'sentences':[]})
  for i,sentence in enumerate(d['abstract']):
   line=f'({i}) {sentence}\n';candidate='\n'.join(chosen[:-1]+[chosen[-1]+line])
   if count(tok,base_prompt(claim,candidate,mode))>BUDGET:break
   chosen[-1]+=line;included[-1]['sentences'].append(i)
  else:continue
  break
 context='\n'.join(chosen).strip();prompt=base_prompt(claim,context,mode);n=count(tok,prompt)
 if n>BUDGET:raise ValueError(f'prompt budget exceeded: {n}')
 return prompt,included,n
def main():
 commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()
 if subprocess.run(['git','status','--porcelain'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip():raise SystemExit('Formal run requires a clean Git worktree')
 data=ROOT/'data';claims={x['id']:x for x in map(json.loads,(data/'claims_dev.jsonl').read_text(encoding='utf-8').splitlines())}; split=[json.loads(x) for x in (data/'claims_dev_split.jsonl').read_text(encoding='utf-8').splitlines()]
 rawdocs=[json.loads(x) for x in (data/'corpus.jsonl').read_text(encoding='utf-8').splitlines()];docs={int(d['doc_id']):d for d in rawdocs}
 ids=json.loads((data/'doc_ids.json').read_text(encoding='utf-8'));mat=np.load(data/'dense_vectors.npy');enc=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu');tok=AutoTokenizer.from_pretrained(TOK_REPO,revision=TOK_REV);client=OpenAI(base_url=BASE,api_key='ollama',timeout=300)
 rid='lr2-dev-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:4];out=ROOT/'runs'/rid;out.mkdir(parents=True)
 meta={'run_id':rid,'experiment':'LR2 dev k and oracle comparison','role':'final_dev','commit':commit,'model':MODEL,'model_digest':'48b5c57de40c','endpoint':BASE,'temperature':0,'started_utc':datetime.now(timezone.utc).isoformat(),'status':'running','records':0,'split_sha256':sha(data/'manifest.json'),'context_budget_tokens':BUDGET,'max_output_tokens':128,'tokenizer':TOK_REPO,'tokenizer_revision':TOK_REV,'parser_note':'Ollama sometimes serializes schema null as empty string; raw is retained and empty doc_id normalized to null'}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');rows=[]
 def persist():
  (out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8');meta['records']=len(rows);(out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 for item in split:
  claim=claims[item['id']];text=claim['claim'];t=time.perf_counter();q=enc.encode([text],normalize_embeddings=True,convert_to_numpy=True)[0];scores=mat@q;top5=[(int(ids[i]),float(scores[i])) for i in np.argsort(-scores,kind='stable')[:5]];retrieval_s=time.perf_counter()-t
  gold={int(did):[sorted(set(e['sentences'])) for e in evs if e.get('label')==item['label']] for did,evs in claim.get('evidence',{}).items()};gold={k:v for k,v in gold.items() if v}
  cond=[('llm_only',[])] + [(f'rag_k{k}',[did for did,_ in top5[:k]]) for k in (1,3,5)]
  if item['label'] in ('SUPPORT','CONTRADICT'):cond.append(('oracle',sorted(gold)[:3]))
  for mode,selected in cond:
   prompt,included,n_prompt=pack(tok,text,selected,docs,mode);t=time.perf_counter();res=client.chat.completions.create(model=MODEL,messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=128,response_format=SCHEMA);gen_s=time.perf_counter()-t;raw=res.choices[0].message.content or '';parsed=None;status='ok'
   try:
    parsed=json.loads(raw);label=parsed['label'];doc_id=parsed['doc_id'];sentences=parsed['sentences'];
    if doc_id=='':doc_id=None;status='normalized_empty_doc_id'
    if label not in LABELS or (doc_id is None and sentences) or (doc_id is not None and (str(doc_id) not in {str(x['doc_id']) for x in included} or any(int(i) not in next(x['sentences'] for x in included if str(x['doc_id'])==str(doc_id)) for i in sentences))):status='invalid_reference'
   except Exception:status='invalid_json';label='INVALID';doc_id=None;sentences=[]
   correct=label==item['label'] and status in ('ok','normalized_empty_doc_id');covered=False
   for did,evidence_sets in gold.items():
    have=next((set(x['sentences']) for x in included if x['doc_id']==did),set())
    if any(set(g).issubset(have) for g in evidence_sets):covered=True
   cited_correct=False
   if doc_id is not None and correct:
    have=set(sentences); cited_correct=any(int(doc_id)==did and any(set(g).issubset(have) for g in sets) for did,sets in gold.items())
   rows.append({'claim_id':item['id'],'mode':mode,'gold_label':item['label'],'pred_label':label,'correct':correct,'parse_status':status,'gold_evidence':gold,'retrieval_top5':[{'doc_id':d,'score':s} for d,s in top5],'selected_doc_ids':selected,'passed_evidence':included,'evidence_covered':covered,'doc_id':doc_id,'sentences':sentences,'citation_correct':cited_correct,'prompt_tokens':n_prompt,'prompt':prompt,'raw_answer':raw,'parsed_answer':parsed,'retrieval_s':retrieval_s,'generation_s':gen_s,'usage':res.usage.model_dump() if res.usage else {}});persist()
 meta.update({'status':'completed','finished_utc':datetime.now(timezone.utc).isoformat()});persist();print(json.dumps({'run_id':rid,'records':len(rows)}))
if __name__=='__main__':main()
