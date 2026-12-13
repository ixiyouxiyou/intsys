import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from huggingface_hub import model_info
from transformers import AutoTokenizer
ROOT=Path(__file__).parent
p=ROOT/'data/raw/pride_and_prejudice.txt'
repo='Qwen/Qwen2.5-3B-Instruct'
info=model_info(repo)
tok=AutoTokenizer.from_pretrained(repo,revision=info.sha)
h=hashlib.sha256(p.read_bytes()).hexdigest()
manifest={'source':'Project Gutenberg eBook #1342, Pride and Prejudice','source_url':'https://www.gutenberg.org/cache/epub/1342/pg1342.txt','downloaded_at_utc':datetime.now(timezone.utc).isoformat(),'text_sha256':h,'bytes':p.stat().st_size,'tokenizer':repo,'tokenizer_revision':info.sha,'tokenizer_vocab_size':len(tok),'expected_prompt_lengths':'measured by tokenizer.apply_chat_template over user prompts; server usage.prompt_tokens stored per request','runs':[]}
(ROOT/'data/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest,indent=2))
