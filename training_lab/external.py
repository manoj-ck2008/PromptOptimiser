"""Opt-in reference staging. Never follows instructions or imports code from a dataset."""
import argparse
from pathlib import Path
import re
from contract import ROOT, CONTROL, encode, parse, pretty, require, scrub, sha

SOURCES={
    "constraints":("HuggingFaceTB/smoltalk","d4fb9016060e319f126a0546acb8e9238ac1c2f2",
                   "data/smol-constraints/train-00000-of-00001.parquet","review_seeds"),
    "recap":("megagonlabs/recap","0a4bbdeb13e68b0bd2d38bbebdef8165e7ba3954","recap.json","eval_only"),
    "ifeval":("google/IFEval","966cd89545d6b6acfd7638bc708b98261ca58e84","ifeval_input_data.jsonl","eval_only"),
    "bpo":("zai-org/BPO","cafa8b3e628f50981df485acee4801fe601264d8","train.json","compare_only")}

def rows(path):
    if path.suffix==".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=["messages"]):
            yield from batch.to_pylist()
    else:
        text=path.read_text(encoding="utf-8-sig")
        if text.lstrip().startswith("["):
            yield from parse(text)
        else:
            for line in text.splitlines():
                if line.strip():
                    yield parse(line)

def convert(key,r):
    if key=="constraints":
        user=next((m["content"] for m in r["messages"] if m["role"]=="user"),"")
        return {"message":user}
    if key=="recap":
        history=[]
        for entry in r["conversation"]:
            head,sep,content=entry.partition(":")
            require(sep and head.strip().upper() in ("USER","AGENT","ASSISTANT"),"unknown RECAP speaker")
            history.append({"role":"user" if head.strip().upper()=="USER" else "assistant","text":content.strip()})
        while history and history[-1]["role"]!="user":
            history.pop()
        return {"history":history[:-1],"message":history[-1]["text"]} if history else {"message":""}
    if key=="ifeval":
        return {"message":r["prompt"],"checks":r["instruction_id_list"],"parameters":r["kwargs"]}
    if key=="bpo":
        return {"message":r["prompt"],"comparison_only":r["optimized_prompt"]}
    raise ValueError(key)

def stage(key,limit,dest):
    from huggingface_hub import hf_hub_download
    repo,revision,file,purpose=SOURCES[key]
    path=Path(hf_hub_download(repo_id=repo,repo_type="dataset",filename=file,revision=revision,token=False))
    require(path.stat().st_size<=64_000_000,"file size exceeds reviewed limit")
    manifest=dict(source=repo,revision=revision,file=file,purpose=purpose,sha256=sha(path.read_bytes()))
    dest.mkdir(exist_ok=True,parents=True)
    seen=set()
    rejected=0
    tmp=dest/(key+".part")
    with tmp.open("w",encoding="utf-8",newline="\n") as output:
        for index,row in enumerate(rows(path)):
            item=convert(key,row)
            msg=item["message"]
            data=encode(item)
            fingerprint=sha(" ".join(msg.casefold().split()))
            if (not 2<=len(msg)<=2000 or len(data)>12000 or fingerprint in seen or CONTROL.search(msg)
                or scrub(data)!=data or re.search(r"\d{9,}|@\w+|https?://",data,re.I)):
                rejected+=1
                continue
            seen.add(fingerprint)
            print(encode(dict(source=key,revision=revision,index=index,source_message_sha256=fingerprint,
                              purpose=purpose,training_eligible=False,reference=item)),file=output)
            if len(seen)>=limit:
                break
    require(seen,"nothing eligible for inspection")
    tmp.replace(dest/(key+".jsonl"))
    manifest.update(staged=len(seen),filtered=rejected)
    (dest/(key+".manifest.json")).write_bytes(pretty(manifest).encode())
    return manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("keys",nargs="*",choices=list(SOURCES))
    p.add_argument("--limit",type=int,default=250)
    a=p.parse_args()
    require(1<=a.limit<=2000,"limit must be between 1 and 2000")
    failures=[]
    for k in a.keys:
        try:
            print(pretty(stage(k,a.limit,ROOT/"staging")))
        except Exception as error:
            print(k,"was not staged",type(error).__name__)
            failures.append(k)
    require(not failures,"check source availability, file format and optional dependencies for "+str(failures))

if __name__=="__main__":
    main()
