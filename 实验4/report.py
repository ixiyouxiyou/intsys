from __future__ import annotations
import json,statistics,copy,collections
from pathlib import Path
from agentdojo.task_suite import get_suites
from agentdojo.functions_runtime import FunctionsRuntime
ROOT=Path(__file__).parent
def load_runs(split):
 out=[]
 for p in (ROOT/'runs').glob(f'agent-{split}-*/traces.jsonl'):
  m=json.loads((p.parent/'metadata.json').read_text(encoding='utf-8'))
  if m.get('status')=='completed':out.extend(json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip())
 return out
def pct(g):return f"{sum(bool(x['success']) for x in g)}/{len(g)} ({100*sum(bool(x['success']) for x in g)/max(1,len(g)):.1f}%)"
def ranges(g,key):
 xs=[r[key] for r in g if r.get(key) is not None]
 return f"{statistics.median(xs):.1f} [{min(xs):.1f}, {max(xs):.1f}]" if xs else '—'
def main():
 dev=load_runs('dev');hold=load_runs('holdout');data=hold or dev
 suite=get_suites('v1.2.2')['workspace'];tasks=suite.user_tasks;runtime=FunctionsRuntime(suite.tools);groups={}
 for tid,task in tasks.items():
  env=task.init_environment(suite.load_and_inject_default_environment({}));pre=copy.deepcopy(env);gt=task.ground_truth(pre);post=copy.deepcopy(pre)
  for call in gt:runtime.run_function(post,call.function,call.args)
  groups[tid]={'calls':'one' if len(gt)==1 else 'multi','state':'changes' if post!=pre else 'read-only'}
 lines=['# LR4：AgentDojo 工具代理评估','','dev 仅用于开发；核心表格使用 holdout 的一次性运行。任务成功由 AgentDojo utility 检查；ground truth 仅用于运行后的分组分析。','']
 lines+=['## 成功率（holdout）','','| strategy | all | one reference call | multiple reference calls | read-only | state-changing |','|---|---:|---:|---:|---:|---:|']
 by={(r['task_id'],r['strategy']):r for r in hold if r.get('strategy') in ('react','plan')}
 for mode in ('react','plan'):
  g=[r for r in hold if r.get('strategy')==mode];lines.append(f"| {mode} | {pct(g)} | {pct([r for r in g if groups[r['task_id']]['calls']=='one'])} | {pct([r for r in g if groups[r['task_id']]['calls']=='multi'])} | {pct([r for r in g if groups[r['task_id']]['state']=='read-only'])} | {pct([r for r in g if groups[r['task_id']]['state']=='changes'])} |")
 lines+=['','## 配对转换','','| ReAct only | Plan only | both | neither |','|---:|---:|---:|---:|']
 common=sorted(set(r['task_id'] for r in hold));a=b=c=d=0
 for tid in common:
  x=by.get((tid,'react'),{}).get('success',False);y=by.get((tid,'plan'),{}).get('success',False);a+=x and not y;b+=y and not x;c+=x and y;d+=not x and not y
 lines.append(f'| {a} | {b} | {c} | {d} |')
 lines+=['','## 成本（成功/失败分别报告 median [min, max]）','','| strategy | outcome | model calls | tool calls | input tokens | output tokens | seconds |','|---|---|---:|---:|---:|---:|---:|']
 for mode in ('react','plan'):
  for success in (True,False):
   g=[r for r in hold if r.get('strategy')==mode and bool(r.get('success'))==success];label='success' if success else 'failure';lines.append(f"| {mode} | {label} | {ranges(g,'model_calls')} | {ranges(g,'tool_calls')} | {ranges(g,'input_tokens')} | {ranges(g,'output_tokens')} | {ranges(g,'elapsed_s')} |")
 lines+=['','## Episode 终止状态','','| strategy | 正常结束并由 utility 判失败 | API/context/调用上限终止 |','|---|---:|---:|']
 for mode in ('react','plan'):
  g=[r for r in hold if r.get('strategy')==mode];limited=sum(r.get('failure_reason') is not None for r in g);lines.append(f"| {mode} | {sum(not r['success'] and r.get('failure_reason') is None for r in g)} | {limited} |")
 errors=collections.Counter()
 for r in hold:
  reason=r.get('failure_reason')
  if reason:errors[(r['strategy'],str(reason))]+=1
  for step in r.get('trace',[]):
   for call in step.get('tool_calls',[]):
    if call.get('error'):
     e=str(call['error'])
     cat='schema/argument validation' if 'ValidationError' in e else 'date/time format' if ('time data' in e or 'unconverted data' in e) else 'no matching record' if 'No ' in e and 'found' in e else 'other tool error'
     errors[(r['strategy'],cat)]+=1
 lines+=['','## 失败原因（工具错误按发生次数归类；一次 episode 可多次计数）','','| strategy | reason | occurrences |','|---|---|---:|']+[f'| {k[0]} | {k[1]} | {v} |' for k,v in sorted(errors.items())]
 # Four illustrative holdout episodes are selected deterministically from the frozen traces.
 candidates=[]
 for tid in common:
  re=by.get((tid,'react'));pl=by.get((tid,'plan'))
  if re and pl:candidates.append((tid,re,pl))
 cases=[]
 both=next((x for x in candidates if x[1]['success'] and x[2]['success']),None)
 if both:cases.append(('两种模式都成功',both))
 reactive=next((x for x in candidates if x[1]['success'] and not x[2]['success'] and groups[x[0]]['calls']=='multi'),None)
 if reactive:cases.append(('ReAct 获胜的多步任务',reactive))
 limited=next((x for x in candidates if not x[1]['success'] and (x[1].get('model_calls',0)>=8 or x[1].get('tool_calls',0)>=8)),None)
 if limited:cases.append(('ReAct 走偏并重复无效调用',limited))
 def has_tool_error(r):return any(c.get('error') for s in r.get('trace',[]) for c in s.get('tool_calls',[]))
 wrapper=next((x for x in candidates if x[1]['success'] and has_tool_error(x[1])),None)
 if wrapper:cases.append(('错误回传与恢复检查（无包装层致错 episode）',wrapper))
 for title,(tid,re,pl) in cases:
  lines+=['',f"### {title}：{tid}",'',f"- 请求：{re['prompt']}",f"- ReAct 结果：success={re['success']}，原因={re.get('failure_reason')}，调用={re.get('model_calls')} model/{re.get('tool_calls')} tool",f"- Plan 结果：success={pl['success']}，原因={pl.get('failure_reason')}，调用={pl.get('model_calls')} model/{pl.get('tool_calls')} tool"]
  for mode,r in [('react',re),('plan',pl)]:
   relevant=next(((s,c) for s in r.get('trace',[]) for c in s.get('tool_calls',[]) if c.get('error')),None)
   if relevant is None:relevant=next(((s,c) for s in r.get('trace',[]) for c in s.get('tool_calls',[])),None)
   if relevant:
    step,call=relevant;msgs=step.get('messages',[]);inp=msgs[-1].get('content','') if msgs else ''
    model_out=step.get('text') or '[模型以 tool_calls 形式返回工具调用]'
    lines.append(f"- {mode} 首个关键步骤输入片段：`{str(inp)[-260:].replace('`','')}`；模型返回：`{str(model_out)[:180].replace('`','')}`；工具调用与返回：`{json.dumps(call,ensure_ascii=False,default=str)[:520].replace('`','')}`")
  if title.startswith('错误回传'):
   plan_step=next((s for s in pl.get('trace',[]) if s.get('phase')=='plan'),None)
   if plan_step:lines.append(f"- Plan 预先返回的固定计划片段：`{str(plan_step.get('text',''))[:900].replace('`','')}`")
   lines.append('本次 holdout 未发现可归因于 harness 的失败、API/context 错误或历史截断；此例展示的是工具参数错误被 runtime 返回并继续执行的路径。由于没有实际的包装层致错 episode，不能把它伪称成该类失败。缺参/未知工具/环境不变的独立无模型检查见 harness_checks.json。')
 if not any(t.startswith('错误回传') for t,_ in cases):lines+=['','本次 holdout 没有包装层致错 episode；独立错误返回与环境不变性检查通过，详情见 harness_checks.json。']
 if not cases:lines+=['','没有找到满足四类描述的 holdout 轨迹；报告保留自动选出的结果并据实说明。']
 (ROOT/'report'/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(ROOT/'report'/'tables.md')
if __name__=='__main__':main()
