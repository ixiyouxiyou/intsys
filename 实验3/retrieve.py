from __future__ import annotations
import hashlib,json,re,time,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer,AutoModelForSequenceClassification
ROOT=Path(__file__).parent; D=ROOT.parent/'实验2'/'data'
CE_NAME='cross-encoder/ms-marco-MiniLM-L6-v2';CE_REV='233902d25c440f23af6f7d6e94d2946bac0bee0a'
def tok(s):return re.findall(r'[a-z0-9]+',s.lower())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
 docs=[json.loads(x) for x in (D/'corpus.jsonl').read_text(encoding='utf-8').splitlines()]; ids=[int(x) for x in json.loads((D/'doc_ids.json').read_text(encoding='utf-8'))]; mat=np.load(D/'dense_vectors.npy'); return docs,ids,mat
class BM25Index:
 def __init__(self,docs,k1=1.2,b=.75):
  self.k1=k1;self.b=b;self.N=len(docs);self.ids=[];self.lengths=[];self.freqs=[];self.postings=defaultdict(list);df=Counter()
  for i,d in enumerate(docs):
   self.ids.append(int(d['doc_id']));words=tok(d['title']+' '+' '.join(d['abstract']));counts=Counter(words);self.freqs.append(counts);self.lengths.append(len(words));df.update(counts.keys())
   for term in counts:self.postings[term].append(i)
  self.avg=sum(self.lengths)/max(1,self.N);self.idf={t:float(np.log(1+(self.N-n+.5)/(n+.5))) for t,n in df.items()}
 def search(self,query):
  terms=set(tok(query));candidates=set(i for t in terms for i in self.postings.get(t,[]));scored=[]
  for i in candidates:
   L=self.lengths[i];counts=self.freqs[i];score=sum(self.idf[t]*counts[t]*(self.k1+1)/(counts[t]+self.k1*(1-self.b+self.b*L/self.avg)) for t in terms if counts[t])
   if score>0:scored.append((self.ids[i],float(score)))
  return sorted(scored,key=lambda x:(-x[1],x[0]))[:20]
def rrf(dense,bm,top=20):
 scores={};parts={}
 for name,ranked in [('dense',dense[:20]),('bm25',bm[:20])]:
  for rank,(did,_) in enumerate(ranked,1):
   parts.setdefault(did,{})[name]=1/(60+rank);scores[did]=scores.get(did,0)+1/(60+rank)
 return sorted([(did,scores[did],parts[did]) for did in scores],key=lambda x:(-x[1],x[0]))[:top]
def selfcheck():
 toy=[{'doc_id':1,'title':'rare word','abstract':[]},{'doc_id':2,'title':'rare rare word','abstract':[]},{'doc_id':3,'title':'other term','abstract':[]}];idx=BM25Index(toy);rank=idx.search('rare rare')
 assert [x[0] for x in rank]==[2,1] and idx.search('absent')==[]
 fused=rrf([(10,1.0),(20,.9)],[(20,1.0),(30,.8)])
 assert fused[0][0]==20
def main():
 selfcheck()
 split=sys.argv[1] if len(sys.argv)>1 else 'dev'; split_file='claims_dev_split.jsonl' if split=='dev' else 'claims_holdout.jsonl'; data_split=D/split_file; claims={x['id']:x for x in map(json.loads,(D/'claims_dev.jsonl').read_text(encoding='utf-8').splitlines())}; chosen=[json.loads(x) for x in data_split.read_text(encoding='utf-8').splitlines()]
 status=subprocess.run(['git','status','--porcelain'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()
 if status:raise SystemExit('Retrieval runs require a clean Git worktree: '+status)
 selection_path=ROOT/'selection.json'
 if split=='holdout' and not selection_path.exists():raise SystemExit('Holdout retrieval requires committed selection.json')
 docs,ids,mat=load(); byid={int(d['doc_id']):d for d in docs}; index_start=time.perf_counter();bm_index=BM25Index(docs);bm25_build_s=time.perf_counter()-index_start; model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu'); ce_tok=AutoTokenizer.from_pretrained(CE_NAME,revision=CE_REV); ce=AutoModelForSequenceClassification.from_pretrained(CE_NAME,revision=CE_REV).eval().to('cpu')
 out=ROOT/'runs'/f'retrieval-{split}';out.mkdir(parents=True,exist_ok=True); rows=[]
 for item in chosen:
  c=claims[item['id']];q=c['claim'];t=time.perf_counter();qv=model.encode([q],normalize_embeddings=True,convert_to_numpy=True)[0];encode_time=time.perf_counter()-t;t=time.perf_counter();dense_s=mat@qv;dense=[(int(ids[i]),float(dense_s[i])) for i in np.argsort(-dense_s,kind='stable')[:20]];td=time.perf_counter()-t
  t=time.perf_counter();bm=bm_index.search(q);tb=time.perf_counter()-t
  t=time.perf_counter();rr=rrf(dense,bm);tr=time.perf_counter()-t
  pair_docs=[byid[did]['title']+' '+' '.join(byid[did]['abstract']) for did,_,_ in rr];t=time.perf_counter();batch=ce_tok([q]*len(pair_docs),pair_docs,truncation='only_second',max_length=512,padding=True,return_tensors='pt');
  with torch.inference_mode():ce_scores=ce(**batch).logits.squeeze(-1).cpu().numpy()
  ce_time=time.perf_counter()-t
  reranked=sorted([(rr[i][0],float(ce_scores[i])) for i in range(len(rr))],key=lambda x:(-x[1],x[0]))
  gold=set()
  for did,evs in c.get('evidence',{}).items():
   if any(ev.get('label')==item['label'] for ev in evs):gold.add(int(did))
  lists={'dense':dense,'bm25':bm,'rrf':[(x[0],x[1]) for x in rr],'rrf_ce':reranked}
  for name,ls in lists.items():
   ids20=[x[0] for x in ls]; relevant=gold.intersection(ids20)
   rows.append({'claim_id':item['id'],'label':item['label'],'variant':name,'gold_ids':sorted(gold),'ranked_ids':ids20,'scores':[x[1] for x in ls],'rrf_contributions':{str(x[0]):x[2] for x in rr} if name in ('rrf','rrf_ce') else {},'hit3':bool(set(ids20[:3])&gold),'recall3':len(set(ids20[:3])&gold)/max(1,len(gold)),'mrr3':next((1/(i+1) for i,x in enumerate(ids20[:3]) if x in gold),0),'recall20':len(relevant)/max(1,len(gold)),'times_s':{'query_encode':encode_time,'dense_search':td,'bm25':tb,'rrf':tr,'rerank':ce_time}})
  if len(rows)%20==0:(out/'rankings.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
 (out/'rankings.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8');meta={'split':split,'records':len(rows),'count_queries':len(chosen),'bm25_index_build_s':bm25_build_s,'bm25_k1':1.2,'bm25_b':0.75,'bm25_tokenizer':'lowercase re [a-z0-9]+','model':'sentence-transformers/all-MiniLM-L6-v2','model_revision':'1110a243fdf4706b3f48f1d95db1a4f5529b4d41','cross_encoder':CE_NAME,'cross_encoder_revision':CE_REV,'corpus_sha256':sha(D/'corpus.jsonl'),'index_sha256':sha(D/'dense_vectors.npy'),'commit':subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip(),'status':'completed'}
 if split=='holdout':meta['selection_sha256']=sha(selection_path)
 (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(out)
if __name__=='__main__':main()
