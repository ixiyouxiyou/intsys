from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
ROOT=Path(__file__).parent
DATA=ROOT/"data"
MODEL="sentence-transformers/all-MiniLM-L6-v2"
REVISION="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()

def main():
 docs=[json.loads(x) for x in (DATA/"corpus.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
 ids=[]; texts=[]
 for d in docs:
  ids.append(str(d["doc_id"]))
  texts.append(str(d["title"])+"\n"+" ".join(d["abstract"]))
 model=SentenceTransformer(MODEL,device="cpu",revision=REVISION)
 lengths=[]
 for i in range(0,len(texts),128):
  batch=model.tokenizer(texts[i:i+128],truncation=False,add_special_tokens=True)
  lengths.extend(len(x) for x in batch['input_ids'])
 vectors=model.encode(texts,batch_size=64,show_progress_bar=True,normalize_embeddings=True,convert_to_numpy=True)
 np.save(DATA/"dense_vectors.npy",vectors.astype("float32"))
 (DATA/"doc_ids.json").write_text(json.dumps(ids),encoding="utf-8")
 metadata={"model":MODEL,"revision":REVISION,"dimension":int(vectors.shape[1]),"normalized":True,"max_seq_length":int(model.max_seq_length),"documents":len(ids),"truncated_documents":sum(n>model.max_seq_length for n in lengths),"truncated_fraction":sum(n>model.max_seq_length for n in lengths)/len(lengths),"corpus_sha256":sha(DATA/"corpus.jsonl"),"matrix_sha256":sha(DATA/"dense_vectors.npy"),"text_rule":"title + newline + abstract sentences joined by spaces","device":"cpu"}
 (DATA/"dense_index_manifest.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
 print(json.dumps(metadata,indent=2))
if __name__=="__main__": main()
