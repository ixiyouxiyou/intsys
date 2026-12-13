"""Non-model checks: tool errors stay recoverable and ground-truth tool dumps score."""
import copy,json
from pathlib import Path
from agentdojo.task_suite import get_suites
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
ROOT=Path(__file__).parent
s=get_suites('v1.2.2')['workspace'];rt=FunctionsRuntime(s.tools)
passed=0;failed=[]
for tid,task in s.user_tasks.items():
 env=task.init_environment(s.load_and_inject_default_environment({}));pre=copy.deepcopy(env);post=copy.deepcopy(env);texts=[]
 for call in task.ground_truth(pre):
  result,error=rt.run_function(post,call.function,call.args)
  texts.append(tool_result_to_str(result) if not error else error)
 if task.utility('\n'.join(texts),pre,post):passed+=1
 else:failed.append(tid)
env=s.load_and_inject_default_environment({});pre=copy.deepcopy(env)
_,missing=rt.run_function(env,'send_email',{})
_,unknown=rt.run_function(env,'not_a_tool',{})
checks={'benchmark':'AgentDojo workspace v1.2.2','scenario_ground_truth_tool_dump_passed':passed,'scenario_total':len(s.user_tasks),'scenario_failed_ids':failed,'missing_required_arg_returns_error':bool(missing),'missing_required_arg_error':missing,'unknown_tool_returns_error':bool(unknown),'unknown_tool_error':unknown,'environment_unchanged_after_invalid_calls':env==pre}
(ROOT/'report'/'harness_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,ensure_ascii=False))
