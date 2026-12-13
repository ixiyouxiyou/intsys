import json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).parent
def main():
 rows=[json.loads(x) for x in (ROOT/'runs'/'retrieval-dev'/'rankings.jsonl').read_text(encoding='utf-8').splitlines()];scores={}
 for v in ['bm25','rrf','rrf_ce']:
  g=[r for r in rows if r['variant']==v and r['label'] in ('SUPPORT','CONTRADICT')];scores[v]={'mrr3':sum(r['mrr3'] for r in g)/max(1,len(g)),'recall3':sum(r['recall3'] for r in g)/max(1,len(g)),'n':len(g)}
 # Complexity tie-break is explicit: lexical < rank fusion < cross-encoder.
 priority={'bm25':0,'rrf':1,'rrf_ce':2};chosen=sorted(scores,key=lambda v:(-scores[v]['mrr3'],-scores[v]['recall3'],priority[v]))[0]
 cfg={'rule':'max dev MRR@3; tie: max dev Recall@3; tie: simpler method (BM25 < RRF < RRF+CE)','selected':chosen,'dev_metrics':scores,'dev_rankings_sha256':hashlib.sha256((ROOT/'runs'/'retrieval-dev'/'rankings.jsonl').read_bytes()).hexdigest(),'code_commit':subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT.parent,capture_output=True,text=True).stdout.strip()}
 (ROOT/'selection.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8');print(json.dumps(cfg,indent=2))
if __name__=='__main__':main()
