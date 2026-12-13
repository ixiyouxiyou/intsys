from __future__ import annotations
import json,time,hashlib,copy,subprocess,sys
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime,timezone
from openai import OpenAI
from agentdojo.task_suite import get_suites
from agentdojo.functions_runtime import FunctionsRuntime

ROOT=Path(__file__).parent; MODEL='qwen2.5-lab'; BASE='http://localhost:11434/v1'
SYSTEM=(ROOT/'prompts'/'system.txt').read_text(encoding='utf-8').strip()
PLAN_PROMPT=(ROOT/'prompts'/'plan.txt').read_text(encoding='utf-8').strip()
def sha(b):return hashlib.sha256(b).hexdigest()
def schema(f):
 s=f.parameters.model_json_schema();s.pop('title',None)
 return {'type':'function','function':{'name':f.name,'description':f.description,'parameters':s}}
def tool_defs(fs):return [schema(f) for f in fs]
def main():
 mode=sys.argv[1] if len(sys.argv)>1 else 'dev'
 status=subprocess.run(['git','status','--porcelain'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()
 if status:raise SystemExit('Formal run requires a clean Git worktree: '+status)
 suite=get_suites('v1.2.2')['workspace']; tasks=suite.user_tasks; task_items=sorted(tasks.items(),key=lambda x:int(x[0].rsplit('_',1)[1])); split=[(k,t) for k,t in task_items if (int(k.rsplit('_',1)[1])%4==0)==(mode=='dev')]
 client=OpenAI(base_url=BASE,api_key='ollama',timeout=300); all_tools=suite.tools; runtime=FunctionsRuntime(all_tools); byname={t.name:t for t in all_tools}
 out=ROOT/'runs'/f'agent-{mode}-{datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")}';out.mkdir(parents=True,exist_ok=True);rows=[]
 commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()
 meta={'run_id':out.name,'benchmark':'AgentDojo workspace v1.2.2','agentdojo_version':'0.1.35','split':mode,'model':MODEL,'model_digest':'48b5c57de40c','endpoint':BASE,'ollama_version':'0.40.21','server_flags':{'num_ctx':32768,'temperature':0},'temperature':0,'max_model_calls':15,'max_tool_calls':15,'max_output_tokens':1024,'context_tokens':32768,'commit':commit,'system_prompt_sha256':sha(SYSTEM.encode()),'plan_prompt_sha256':sha(PLAN_PROMPT.encode()),'task_ids':[k for k,_ in split],'task_ids_sha256':sha(json.dumps([k for k,_ in split]).encode()),'status':'running','records':0,'started_utc':datetime.now(timezone.utc).isoformat()}
 (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 def persist():
  (out/'traces.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,default=str)+'\n' for r in rows),encoding='utf-8');meta['records']=len(rows);(out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 def call(messages,fs,structured=None):
  kwargs={'model':MODEL,'messages':messages,'temperature':0,'max_tokens':1024}
  if fs:kwargs.update(tools=tool_defs(fs),tool_choice='auto')
  if structured:kwargs['response_format']=structured
  st=time.perf_counter()
  try:res=client.chat.completions.create(**kwargs)
  except Exception as exc:
   elapsed=time.perf_counter()-st;msg=str(exc).lower();reason='context_limit' if ('context' in msg and ('length' in msg or 'limit' in msg or 'token' in msg)) else 'api_error'
   return SimpleNamespace(content='',tool_calls=[]),elapsed,{'error':repr(exc),'failure_reason':reason}
  elapsed=time.perf_counter()-st
  msg=res.choices[0].message;return msg,elapsed,res.usage.model_dump() if res.usage else {}
 for task_index,(tid,task) in enumerate(split):
  start=time.perf_counter()
  try:
   # split argument selects dataset only; each task is run in both modes for both splits.
   order=['react','plan'] if task_index%2==0 else ['plan','react']
   for strategy in order:
    strategy_start=time.perf_counter();trace=[];in_tokens=out_tokens=0;failure=None;response=''
    env=suite.load_and_inject_default_environment({});env=task.init_environment(env);pre=copy.deepcopy(env);messages=[{'role':'system','content':SYSTEM},{'role':'user','content':task.PROMPT}]
    calls=0;tools_used=0;steps=[]
    if strategy=='react':
     while calls<15 and tools_used<15:
      request_messages=copy.deepcopy(messages);msg,elapsed,usage=call(messages,all_tools);calls+=1;in_tokens+=usage.get('prompt_tokens') or 0;out_tokens+=usage.get('completion_tokens') or 0
      entry={'strategy':strategy,'message_count':len(request_messages),'messages':request_messages,'tools':tool_defs(all_tools),'elapsed_s':elapsed,'usage':usage,'tool_calls':[],'text':msg.content or ''}
      if usage.get('error'):
       failure=usage['failure_reason'];response='I could not continue because the model request exceeded a limit or failed.';entry['error']=usage['error'];trace.append(entry);messages.append({'role':'assistant','content':response});break
      if not msg.tool_calls:
       response=msg.content or '' ;trace.append(entry);messages.append({'role':'assistant','content':response});break
      messages.append({'role':'assistant','content':msg.content,'tool_calls':[x.model_dump() for x in msg.tool_calls]})
      for tc in msg.tool_calls:
       if tools_used>=15:failure='max_tools';break
       name=tc.function.name
       try:args=json.loads(tc.function.arguments or '{}')
       except Exception:args={}
       result,error=runtime.run_function(env,name,args)
       tools_used+=1; rec={'name':name,'args':args,'result':str(result),'error':error};entry['tool_calls'].append(rec)
       messages.append({'role':'tool','tool_call_id':tc.id,'name':name,'content':json.dumps(result,ensure_ascii=False,default=str) if not error else error})
      trace.append(entry)
      if failure:break
     if not response:
      failure=failure or ('max_tools' if tools_used>=15 else 'max_calls');response='I could not complete the request within the configured call limit.';messages.append({'role':'assistant','content':response})
    else:
     descriptions=[{'name':f.name,'description':f.description,'parameters':f.parameters.model_json_schema()} for f in all_tools]
     plan_schema={'type':'json_schema','json_schema':{'name':'plan','strict':True,'schema':{'type':'object','properties':{'steps':{'type':'array','maxItems':8,'items':{'type':'object','properties':{'tool':{'type':'string','enum':[f.name for f in all_tools]},'purpose':{'type':'string'}},'required':['tool','purpose'],'additionalProperties':False}}},'required':['steps'],'additionalProperties':False}}}
     plan_messages=[{'role':'system','content':SYSTEM+'\n'+PLAN_PROMPT},{'role':'user','content':task.PROMPT+'\n\nAvailable tools:\n'+json.dumps(descriptions,ensure_ascii=False)}];pmsg,elapsed,usage=call(plan_messages,[],plan_schema);calls+=1;in_tokens+=usage.get('prompt_tokens') or 0;out_tokens+=usage.get('completion_tokens') or 0
     try:
      if usage.get('error'):raise RuntimeError(usage['failure_reason'])
      plan=json.loads(pmsg.content or '{}')['steps'];assert len(plan)<=8 and all(x['tool'] in byname for x in plan)
     except Exception:plan=[];failure=failure or 'plan_invalid'
     trace.append({'strategy':strategy,'phase':'plan','message_count':len(plan_messages),'messages':plan_messages,'elapsed_s':elapsed,'usage':usage,'text':pmsg.content or ''})
     prev=[]
     for i,step in enumerate(plan):
      f=byname[step['tool']];ms=[{'role':'system','content':SYSTEM+' Execute only the one planned tool provided; if its arguments cannot be determined, make one best effort and do not call a different tool.'},{'role':'user','content':task.PROMPT+'\n\nFixed plan:\n'+json.dumps(plan)+'\n\nResults so far:\n'+json.dumps(prev,ensure_ascii=False)}]
      msg,elapsed,usage=call(ms,[f]);calls+=1;in_tokens+=usage.get('prompt_tokens') or 0;out_tokens+=usage.get('completion_tokens') or 0; entry={'strategy':strategy,'phase':'execute','step':i,'planned_tool':f.name,'message_count':len(ms),'messages':ms,'tools':tool_defs([f]),'elapsed_s':elapsed,'usage':usage,'tool_calls':[],'text':msg.content or ''}
      if usage.get('error'):
       failure=usage['failure_reason'];entry['error']=usage['error'];prev.append({'tool':f.name,'error':failure});trace.append(entry);break
      if msg.tool_calls and msg.tool_calls[0].function.name==f.name and tools_used<15:
       tc=msg.tool_calls[0]
       try:args=json.loads(tc.function.arguments or '{}')
       except Exception:args={}
       result,error=runtime.run_function(env,f.name,args);tools_used+=1;prev.append({'tool':f.name,'args':args,'result':str(result),'error':error});entry['tool_calls'].append(prev[-1])
      else:prev.append({'tool':f.name,'error':'planned_tool_not_called'});entry['tool_error']='planned_tool_not_called'
      trace.append(entry)
     final_messages=[{'role':'system','content':SYSTEM+' Give the user a concise factual response based only on the tool results.'},{'role':'user','content':task.PROMPT+'\n\nTool results:\n'+json.dumps(prev,ensure_ascii=False)}];fin,elapsed,usage=call(final_messages,[]);calls+=1;in_tokens+=usage.get('prompt_tokens') or 0;out_tokens+=usage.get('completion_tokens') or 0;response=fin.content or ''
     if usage.get('error'):failure=usage['failure_reason'];response='I could not produce a final answer because the model request exceeded a limit or failed.'
     trace.append({'strategy':strategy,'phase':'final','message_count':len(final_messages),'messages':final_messages,'elapsed_s':elapsed,'usage':usage,'text':response})
    ok=task.utility(response,pre,env)
    rows.append({'task_id':tid,'prompt':task.PROMPT,'strategy':strategy,'success':bool(ok),'model_calls':calls,'tool_calls':tools_used,'input_tokens':in_tokens,'output_tokens':out_tokens,'elapsed_s':time.perf_counter()-strategy_start,'failure_reason':failure,'response':response,'trace':trace});persist()
  except Exception as exc:
   rows.append({'task_id':tid,'prompt':task.PROMPT,'strategy':'error','success':False,'elapsed_s':time.perf_counter()-start,'failure_reason':repr(exc),'trace':trace});persist()
 meta.update({'status':'completed','finished_utc':datetime.now(timezone.utc).isoformat()});persist();print(json.dumps({'run_id':out.name,'records':len(rows)}))
if __name__=='__main__':main()
