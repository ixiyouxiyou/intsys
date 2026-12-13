from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,subprocess,sys,time,uuid
from datetime import datetime,timezone
from pathlib import Path
import yaml
from openai import OpenAI
from transformers import AutoTokenizer
ROOT=Path(__file__).parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():return yaml.safe_load((ROOT/'endpoint.yaml').read_text(encoding='utf-8-sig'))

def make_prompt(tokenizer,book_ids,target,marker,server_overhead_tokens=0):
 tokenizer_target=max(1,target-server_overhead_tokens)
 prefix=f"Request {marker}. Summarize the following text in one sentence. Text:\n"
 lo,hi=0,min(len(book_ids),tokenizer_target);best=None
 while lo<=hi:
  mid=(lo+hi)//2;body=tokenizer.decode(book_ids[:mid],skip_special_tokens=True);content=prefix+body
  n=len(tokenizer.apply_chat_template([{'role':'user','content':content}],tokenize=True,add_generation_prompt=True,return_dict=False))
  if n<=tokenizer_target:best=content;lo=mid+1
  else:hi=mid-1
 if best is None:raise ValueError(f"target too small: {target}")
 estimated=len(tokenizer.apply_chat_template([{'role':'user','content':best}],tokenize=True,add_generation_prompt=True,return_dict=False))+server_overhead_tokens
 return best,estimated

def call(client,model,prompt,max_tokens,extra=None):
 t0=time.perf_counter();first=None;content=[];reason=[];usage=None;chunks=0
 with client.chat.completions.create(model=model,messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=max_tokens,stream=True,stream_options={'include_usage':True},**(extra or {})) as stream:
  for chunk in stream:
   if chunk.choices:
    d=chunk.choices[0].delta
    for v in (getattr(d,'content',None),getattr(d,'reasoning',None),getattr(d,'reasoning_content',None)):
     if v:
      if first is None:first=time.perf_counter()
      chunks+=1
      if v==getattr(d,'content',None):content.append(v)
      else:reason.append(v)
   if chunk.usage:usage=chunk.usage.model_dump()
 t1=time.perf_counter()
 return {'ttft_s':(first-t0) if first else None,'total_s':t1-t0,'completion_tokens':(usage or {}).get('completion_tokens'),'prompt_tokens':(usage or {}).get('prompt_tokens'),'usage':usage,'output':''.join(content),'reasoning':''.join(reason),'stream_chunks':chunks}

def run_request(client,model,tokenizer,book_ids,target,marker,max_tokens,series,extra=None,server_overhead_tokens=0):
 prompt,estimated=make_prompt(tokenizer,book_ids,target,marker,server_overhead_tokens)
 rec=call(client,model,prompt,max_tokens,extra);rec.update({'series':series,'marker':marker,'requested_prompt_tokens':target,'estimated_prompt_tokens':estimated,'token_error':(rec.get('prompt_tokens') or 0)-target,'max_tokens':max_tokens,'prompt':prompt})
 return rec

def clean_git():
 status=subprocess.run(['git','status','--porcelain'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()
 if status:raise SystemExit('Formal runs require a clean Git worktree: '+status)
 return subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()

def write_jsonl(path,rows):path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--experiment',choices=['exp1','exp2','cache','load'],required=True);ap.add_argument('--clients',type=int,default=0);a=ap.parse_args()
 commit=clean_git();started=datetime.now(timezone.utc);cfg=load();model=cfg['model'];client=OpenAI(base_url=cfg['base_url'],api_key='ollama',timeout=3600)
 dm=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'));tok=AutoTokenizer.from_pretrained(cfg['tokenizer_repo'],revision=dm['tokenizer_revision']);book=(ROOT/'data/raw/pride_and_prejudice.txt').read_text(encoding='utf-8-sig');book_ids=tok.backend_tokenizer.encode(book).ids
 target=ROOT/'runs'/f"{a.experiment}-{started.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}";target.mkdir(parents=True)
 rows=[];meta={'run_id':target.name,'work':'LR1','experiment':a.experiment,'commit':commit,'model':model,'model_digest':cfg.get('model_digest'),'endpoint':cfg['base_url'],'ollama_version':'0.40.21','server_context':cfg['context_length'],'temperature':0,'started_utc':started.isoformat(),'status':'running','records':0,'data_manifest_sha256':sha(ROOT/'data/manifest.json')}
 def persist():
  write_jsonl(target/'results.jsonl',rows);meta['records']=len(rows);(target/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 def add(row):rows.append(row);persist()
 try:
  warm=run_request(client,model,tok,book_ids,256,'warmup-'+uuid.uuid4().hex[:8],16,a.experiment);warm['warmup']=True;(target/'warmup.json').write_text(json.dumps(warm,ensure_ascii=False,indent=2),encoding='utf-8')
  overhead=max(0,(warm.get('prompt_tokens') or 0)-(warm.get('estimated_prompt_tokens') or 0));meta['server_overhead_tokens']=overhead;persist()
  if a.experiment=='exp1':
   for n in cfg['experiments']['exp1_lengths']:
    for i in range(5):add(run_request(client,model,tok,book_ids,n,f"exp1-{n}-{i}-{uuid.uuid4().hex[:6]}",16,'exp1',server_overhead_tokens=overhead))
  elif a.experiment=='exp2':
   for n in cfg['experiments']['exp2_output_lengths']:
    for i in range(5):
     p,_=make_prompt(tok,book_ids,1024,f"exp2-{n}-{i}-{uuid.uuid4().hex[:6]}",overhead)
     add(call(client,model,p,n,extra={'extra_body':{'options':{'num_predict':n,'ignore_eos':True}}}) | {'series':'exp2','requested_output_tokens':n,'prompt':p})
  elif a.experiment=='cache':
   p,_=make_prompt(tok,book_ids,cfg['experiments']['cache_length'],'cache-fixed',overhead)
   for i in range(3):add(call(client,model,p,16) | {'series':'cache','repeat':i+1,'prompt':p})
  elif a.experiment=='load':
   for c in [a.clients] if a.clients else cfg['experiments']['load_clients']:
    count=max(16,4*c);start=time.perf_counter();level_rows=[]
    def job(j):
     p,_=make_prompt(tok,book_ids,1024,f"load-{c}-{j}-{uuid.uuid4().hex[:6]}",overhead)
     r=call(client,model,p,128,extra={'extra_body':{'options':{'num_predict':128,'ignore_eos':True}}});r.update({'series':'load','clients':c,'job':j,'prompt':p});return r
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
     futures=[pool.submit(job,j) for j in range(count)]
     for f in concurrent.futures.as_completed(futures):
      row=f.result();rows.append(row);level_rows.append(row);persist()
    wall=time.perf_counter()-start
    for row in level_rows:row['level_wall_s']=wall
    persist()
  meta.update({'status':'completed','finished_utc':datetime.now(timezone.utc).isoformat()});persist();print(json.dumps({'run_id':target.name,'n':len(rows),'model':model},ensure_ascii=False))
 except Exception as exc:
  meta.update({'status':'failed','finished_utc':datetime.now(timezone.utc).isoformat(),'error':repr(exc)});persist();raise
if __name__=='__main__':main()
