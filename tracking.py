"""Post-register completed experiment folders in their per-lab MLflow stores."""
import json,statistics,sys
from pathlib import Path
import mlflow
ROOT=Path(__file__).parent
def track(lab,folder):
 path=Path(folder).resolve();meta=json.loads((path/'metadata.json').read_text(encoding='utf-8'));rows=[]
 result=path/'results.jsonl'
 if not result.exists():result=path/'traces.jsonl'
 if not result.exists():result=path/'rankings.jsonl'
 if result.exists():rows=[json.loads(x) for x in result.read_text(encoding='utf-8').splitlines() if x.strip()]
 if meta.get('status') not in ('completed','complete'):raise ValueError(f"run is not complete: {meta.get('status')}")
 db=(ROOT/lab/'mlflow.db').resolve();db.parent.mkdir(parents=True,exist_ok=True);mlflow.set_tracking_uri('sqlite:///'+db.as_posix());exp=mlflow.set_experiment(lab.upper())
 tags={'work':lab.upper(),'series':str(meta.get('experiment',meta.get('split','run'))),'commit':str(meta.get('commit','unknown')),'model':str(meta.get('model','unknown')),'source_run_id':str(meta.get('run_id',path.name))}
 client=mlflow.MlflowClient();existing=client.search_runs([exp.experiment_id],filter_string=f"tags.source_run_id = '{tags['source_run_id']}'",max_results=1)
 params={k:meta[k] for k in ('model','model_digest','endpoint','temperature','context_length','context_budget_tokens','context_tokens','max_output_tokens','max_model_calls','max_tool_calls','server_context','server_flags','ollama_version','benchmark','benchmark_version','agentdojo_version','split','experiment','commit','system_prompt_sha256','plan_prompt_sha256','task_ids_sha256') if k in meta}
 report_dir=ROOT/lab/'report'
 report_file=ROOT/lab/f'实验报告{lab[-1]}.md'
 def attach_reading_materials(run_id):
  if report_dir.exists():client.log_artifacts(run_id,str(report_dir),artifact_path='report')
  if report_file.exists():client.log_artifact(run_id,str(report_file),artifact_path='report')
  for name in ('MODEL_SETUP.md','MODEL_LICENSE_Qwen2.5-3B.txt','课程规则与许可证.md'):
   p=ROOT/name
   if p.exists():client.log_artifact(run_id,str(p),artifact_path='environment')
 if existing:
  prior=client.get_run(existing[0].info.run_id).data.params
  for k,v in params.items():
   if k not in prior and v is not None:client.log_param(existing[0].info.run_id,k,str(v)[:450])
  attach_reading_materials(existing[0].info.run_id)
  print(json.dumps({'lab':lab,'source_run_id':tags['source_run_id'],'already_registered':True},ensure_ascii=False));return
 metrics={'record_count':float(len(rows))}
 if rows and 'series' in rows[0] and lab.upper()=='LR1':
  lat=[r.get('ttft_s') for r in rows if r.get('ttft_s') is not None];metrics.update({'median_ttft_s':statistics.median(lat) if lat else 0,'mean_total_s':statistics.mean(r['total_s'] for r in rows if r.get('total_s') is not None) if rows else 0})
 if rows and 'mode' in rows[0] and lab.upper()=='LR2':
  for mode in sorted({r['mode'] for r in rows}):
   group=[r for r in rows if r['mode']==mode];metrics['accuracy_'+mode]=sum(r.get('correct',False) for r in group)/len(group);metrics['parse_success_'+mode]=sum(r.get('parse_status') in ('ok','normalized_empty_doc_id') for r in group)/len(group)
 if rows and 'variant' in rows[0] and lab.upper()=='LR3':
  for variant in sorted({r['variant'] for r in rows}):
   group=[r for r in rows if r['variant']==variant];metrics['mrr3_'+variant]=statistics.mean(r['mrr3'] for r in group);metrics['recall20_'+variant]=statistics.mean(r['recall20'] for r in group)
 if rows and 'strategy' in rows[0] and lab.upper()=='LR4':
  for mode in sorted({r['strategy'] for r in rows}):
   group=[r for r in rows if r['strategy']==mode];metrics['success_rate_'+mode]=sum(r.get('success',False) for r in group)/len(group)
 with mlflow.start_run(run_name=meta.get('run_id',path.name)):
  mlflow.set_tags(tags)
  safe={k:str(v)[:450] for k,v in params.items() if v is not None}
  if safe:mlflow.log_params(safe)
  mlflow.log_metrics(metrics)
  mlflow.log_artifacts(str(path),artifact_path=f"runs/{meta.get('run_id',path.name)}")
  attach_reading_materials(mlflow.active_run().info.run_id)
 print(json.dumps({'lab':lab,'source_run_id':meta.get('run_id',path.name),'metrics':metrics},ensure_ascii=False))
if __name__=='__main__':track(sys.argv[1],sys.argv[2])
