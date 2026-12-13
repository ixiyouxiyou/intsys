import hashlib,json
from pathlib import Path
from agentdojo.task_suite import get_suites
ROOT=Path(__file__).parent
s=get_suites('v1.2.2')['workspace'];items=sorted(s.user_tasks.items(),key=lambda x:int(x[0].rsplit('_',1)[1]))
all_tasks=[{'id':k,'prompt_sha256':hashlib.sha256(t.PROMPT.encode()).hexdigest(),'split':'dev' if int(k.rsplit('_',1)[1])%4==0 else 'holdout'} for k,t in items]
manifest={'benchmark':'AgentDojo','benchmark_version':'v1.2.2','suite':'workspace','agentdojo_version':'0.1.35','tasks_total':len(items),'dev_count':sum(x['split']=='dev' for x in all_tasks),'holdout_count':sum(x['split']=='holdout' for x in all_tasks),'task_ids_sha256':hashlib.sha256(json.dumps(all_tasks,sort_keys=True).encode()).hexdigest(),'tasks':all_tasks}
(ROOT/'data').mkdir(exist_ok=True);(ROOT/'data'/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in manifest.items() if k!='tasks'}))
