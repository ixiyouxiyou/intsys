from __future__ import annotations
import hashlib, json, tarfile
from pathlib import Path
ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw" / "scifact-data.tar.gz"
DATA = ROOT / "data"
EXPECTED = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20), b""): h.update(chunk)
    return h.hexdigest()

def label(claim):
    labels={ev["label"] for group in claim.get("evidence",{}).values() for ev in group}
    if not labels: return "NOINFO"
    return next(iter(labels)) if len(labels)==1 else None

def main():
    archive_hash=sha(RAW)
    if archive_hash != EXPECTED: raise ValueError(f"SciFact archive hash mismatch: {archive_hash}")
    wanted={"data/corpus.jsonl":"corpus.jsonl", "data/claims_train.jsonl":"claims_train.jsonl", "data/claims_dev.jsonl":"claims_dev.jsonl"}
    with tarfile.open(RAW,"r:gz") as tf:
        for member in tf.getmembers():
            if member.name in wanted:
                src=tf.extractfile(member)
                if src is None: raise ValueError(member.name)
                (DATA/wanted[member.name]).write_bytes(src.read())
    claims=[json.loads(line) for line in (DATA/"claims_dev.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by={k:[] for k in ("SUPPORT","CONTRADICT","NOINFO")}; excluded=[]
    for c in claims:
        y=label(c)
        (by[y] if y else excluded).append(c["id"] if y else {"id":c["id"],"reason":"mixed evidence labels"})
    dev=[]; holdout=[]
    for y in ("SUPPORT","CONTRADICT","NOINFO"):
        ids=sorted(by[y],key=lambda i:hashlib.sha256(f"scifact:{i}".encode()).hexdigest())
        dev += [{"id":i,"label":y} for i in ids[:30]]
        holdout += [{"id":i,"label":y} for i in ids[30:]]
    (DATA/"claims_dev_split.jsonl").write_text("".join(json.dumps(x)+"\n" for x in dev),encoding="utf-8")
    (DATA/"claims_holdout.jsonl").write_text("".join(json.dumps(x)+"\n" for x in holdout),encoding="utf-8")
    manifest={"dataset":"SciFact","release":"latest/data.tar.gz","archive_sha256":archive_hash,"expected_sha256":EXPECTED,"record_counts":{"corpus":sum(1 for _ in (DATA/"corpus.jsonl").open(encoding="utf-8")),"claims_train":sum(1 for _ in (DATA/"claims_train.jsonl").open(encoding="utf-8")),"claims_dev_all":len(claims),"dev":len(dev),"holdout":len(holdout),"mixed_excluded":len(excluded)},"class_counts":{"dev":{y:sum(x["label"]==y for x in dev) for y in by},"holdout":{y:sum(x["label"]==y for x in holdout) for y in by}},"files":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in DATA.glob("*.jsonl")},"split_rule":"within each label, first 30 IDs sorted by SHA256('scifact:<id>') are dev; remainder holdout"}
    (DATA/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest["record_counts"],ensure_ascii=False));print(json.dumps(manifest["class_counts"],ensure_ascii=False))
if __name__=="__main__": main()
