"""Private workstation only. Read authenticated snapshots in memory, never extract the ZIP."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import re
import sqlite3
from zipfile import ZipFile
from pathlib import Path
from contract import ROOT, encode, pretty, parse, scrub, sha, require, ACTIONS, CONTROL

PACKS={"private":"Private-corpus.zip","agent7":"agent7_prompt_optimizer_dataset.zip",
       "arc7":"prompt-sample-arc7.zip","gem1":"prompt_optimiser_dataset_gem1.zip"}
LISTS={
    "brief5":"02-01 07-03 10-23 15-08 26-02",
    "digits8":"02-01 07-03 10-23 11-07 16-04 17-06 21-02 23-07",
    "priority10":"02-01 07-03 10-23 11-07 11-10 15-08 18-02 21-02 23-07 26-02"}
LISTS["priority14"]=LISTS["priority10"]+" 16-04 17-06 23-06 27-05"
SETS={k:{"gem1-T"+item for item in v.split()} for k,v in LISTS.items()}

def checked_zip(path,digest):
    with path.open("rb") as fp:
        data=fp.read(8_000_001)
    require(len(data)<=8_000_000 and sha(data)==digest, "unrecognized archive "+path.name)
    with ZipFile(io.BytesIO(data)) as z:
        require(len(z.namelist())==len(set(z.namelist()))<=80,"invalid archive index")
        files={}
        remaining=32_000_000
        for name in z.namelist():
            with z.open(name) as stream:
                content=stream.read(min(remaining,12_000_000)+1)
            require(len(content)<=min(remaining,12_000_000),"stream limit exceeded")
            files[name]=content
            remaining-=len(content)
        sums=files.get("SHA256SUMS",b"").decode("utf-8-sig").splitlines()
        for line in sums:
            h,name=line.split(maxsplit=1)
            require(sha(files[name])==h,"nested integrity failure")
        return files,len(sums)

def records(files,name):
    return [parse(s) for s in files[name].decode("utf-8-sig").splitlines() if s.strip()]

def unique_index(rows):
    out={r["id"]:r for r in rows}
    require(len(rows)==len(out),"duplicate record ID")
    return out

def load_corpus(source):
    from schemas import schema, validate_record
    pins=parse((ROOT/"source-pins.json").read_bytes())
    all_rows={}
    counts=Counter()
    events={}
    clusters=defaultdict(set)
    for pack,file in PACKS.items():
        z,n=checked_zip(source/file,pins[file])
        counts["nested_hashes"]+=n
        pri=pack=="private"
        inputs=records(z,"records/inputs.jsonl" if pri else "01-raw.jsonl")
        labels=unique_index(records(z,"records/labels.jsonl" if pri else "02-labels.jsonl"))
        require(set(labels)==set(unique_index(inputs)), "pair IDs differ")
        if pri:
            provenance=unique_index(records(z,"records/provenance.jsonl"))
            inputs+=records(z,"records/unlabelled.jsonl")
            for t in records(z,"records/turns.jsonl"):
                clusters["sequence/"+t["sequence_id"]].update(t["source_ids"])
        else:
            events[pack]=records(z,"03-events.jsonl")
            counts["events"]+=len(events[pack])
            counts["explicit_accept_events"]+=sum(e.get("explicit_acceptance") is True for e in events[pack])
        for r in inputs:
            key=r["id"]
            require(key not in all_rows, "duplicate ID across packs")
            label=labels.get(key)
            if label:
                counts[label["action"]]+=1
                counts["pairs"]+=1
                counts["pending"]+=int(label["status"]=="pending")
            else:
                counts["fragments"]+=1
            group=r.get("thread") or (label or {}).get("group") or key
            clusters[pack+"/"+group].add(key)
            ev={e["ref"]:e for e in r.get("evidence",[])}
            refs={"input",*ev}
            if r.get("material"):
                refs.add("input.material")
            support=[]
            for s in (label or {}).get("support",[]):
                ref=s.get("ref",s.get("evidence"))
                support.append({"claim":s["claim"],"evidence":ref,"resolved":ref in refs})
                counts["support"]+=1
                counts["unresolved"]+=int(ref not in refs)
                counts["material_refs"]+=int(ref=="input.material")
            counts["material_records"]+=int(any(s["evidence"]=="input.material" for s in support))
            # This blind view is for human review only. Even prior excerpts have uncertain chronology.
            view=dict(message=r["input"],evidence=[{"role":e["role"],"text":e["excerpt"]} for e in ev.values()],
                      material=r.get("material",{}))
            provenance_row=provenance.get(key) if pri else None
            all_rows[key]=dict(schema_version="2.1",id=key,pack=pack,source_sha256=pins[file],blind=view,
                 support=support,split="quarantine",training_eligible=False,
                 offline_only=dict(original=r,proposed=label,provenance=provenance_row,
                 events=[e for e in events.get(pack,[]) if e.get("thread")==r.get("thread")]))
    for file in ("Agent-starter.zip","Synthetic-suite.zip"):
        counts["nested_hashes"]+=checked_zip(source/file,pins[file])[1]
    # Conservative components. Related tasks require manual separation before any private split.
    parent={k:k for k in all_rows}
    def find(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    def link(a,b):
        a,b=find(a),find(b)
        parent[max(a,b)]=min(a,b)
    for ids in clusters.values():
        for key in ids:
            link(key,min(ids))
    link("U-62","arc7-at-01")
    with (source/"research/data/cross_pack_overlaps.csv").open(encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            link(item["id_a"],item["id_b"])
            counts["overlap_edges"]+=1
    with (source/"research/data/digit_unit_token_drift.csv").open(encoding="utf-8-sig") as f:
        drift={row["id"] for row in csv.DictReader(f)}
    queues={**SETS,"drift16":{s for s in drift if s.startswith("gem1-")}}
    doc=schema()
    for k,row in all_rows.items():
        row["family"]=sha(find(k))[:16]
        row["priority"]=0 if k in queues["priority14"] else 1 if k in drift or not all(s["resolved"] for s in row["support"]) else 2
        validate_record(row,doc)
    counts["families_for_review"]=len({r["family"] for r in all_rows.values()})
    counts["drift_queue"]=len(drift)
    require([counts[k] for k in ("pairs","fragments","nested_hashes","support","pending","events")]==[526,100,35,617,526,21],
            "snapshot differs from plan")
    require(set.union(*queues.values())<=all_rows.keys(),"unknown crosswalk ID")
    return all_rows,dict(counts),queues

def database(folder):
    folder.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(folder/"review.sqlite",timeout=5,isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS decisions(
        seq INTEGER PRIMARY KEY, item TEXT, snapshot TEXT, state TEXT, payload TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return db

def current(db,key):
    last=db.execute("SELECT seq,snapshot,state,payload FROM decisions WHERE item=? ORDER BY seq DESC LIMIT 1",(key,)).fetchone()
    return last or (0,None,"pending","{}")

def record(db,row,expected,state,data):
    require(state in ("pending","confirmed","unclear"),"unknown state")
    if state=="confirmed":
        require(data.get("action") in ACTIONS and (data["action"] in ("chat","mode_exit") or data.get("requirements")),
                "list the essential constraint or the decisive missing fact")
    db.execute("BEGIN IMMEDIATE")
    try:
        require(current(db,row["id"])[0]==expected,"another reviewer updated this record, reload")
        db.execute("INSERT INTO decisions(item,snapshot,state,payload) VALUES(?,?,?,?)",
                   (row["id"],sha(encode(row)),state,encode(data)))
        db.commit()
    except BaseException:
        db.rollback()
        raise

def status(db,rows):
    total=Counter()
    for row in rows.values():
        if not row["offline_only"]["proposed"]:
            continue
        seq,h,state,_=current(db,row["id"]) if db else (0,None,"pending","{}")
        if seq and h!=sha(encode(row)):
            state="stale"
        total[state]+=1
    return {"provisional":526,"states":dict(total),"meaning_confirmed":total["confirmed"],
            "review_milestone":total["confirmed"]>=200,"private_export_enabled":False}

def display(value):
    return CONTROL.sub("[control]",scrub(pretty(value)))

def review(db,row):
    seq,_,state,_=current(db,row["id"])
    print("\n",row["id"],state,"\n",display(row["blind"]))
    action=input("Blind action [draft/ask/chat/mode_exit], ? for unclear, reset, skip or quit > ").strip()
    if action=="quit":
        return False
    if action=="reset":
        record(db,row,seq,"pending",{})
    elif action=="?":
        record(db,row,seq,"unclear",{})
    elif action in ACTIONS:
        essentials=input("Essential requirements or blocking gap, separated by | > ")
        avoid=input("Optional or forbidden changes > ")
        data=dict(action=action,requirements=[scrub(t.strip()) for t in essentials.split("|") if t.strip()],avoid=scrub(avoid))
        print("Proposed label, editorial context and reference status for comparison only")
        print(display([row["offline_only"]["proposed"],row["offline_only"]["original"].get("context"),row["support"]]))
        print("Your independent decision",display(data))
        answer=input("Type confirm to save YOUR meaning, ? for uncertain, otherwise skip > ").strip()
        if answer=="confirm":
            record(db,row,seq,"confirmed",data)
        elif answer=="?":
            record(db,row,seq,"unclear",{})
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["audit","review","status"])
    p.add_argument("--source",type=Path,default=ROOT.parent)
    p.add_argument("--id")
    p.add_argument("--count",type=int,default=10)
    args=p.parse_args()
    rows,counts,queues=load_corpus(args.source)
    folder=ROOT/".private"
    if args.mode=="audit":
        print(pretty(counts))
        folder.mkdir(exist_ok=True)
        with (folder/"crosswalk.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(["id",*queues])
            for key in sorted(set.union(*queues.values())):
                writer.writerow([key,*[int(key in group) for group in queues.values()]])
        print("Gemini queue sizes", {k:len(v) for k,v in queues.items()})
        print("Unique flagged IDs",len(set.union(*queues.values())))
        print("Offline only. No examples have been exported.")
        return
    db=database(folder)
    try:
        if args.mode=="review":
            require(args.count>0,"invalid review count")
            queue=[r for r in rows.values() if r["offline_only"]["proposed"] and current(db,r["id"])[2]=="pending"]
            queue.sort(key=lambda r:(r["priority"],sha(r["id"])))
            if args.id:
                require(args.id in rows and rows[args.id]["offline_only"]["proposed"],"unknown review ID")
                queue=[rows[args.id]]
            for row in queue[:args.count]:
                if not review(db,row):
                    break
        print(pretty(status(db,rows)))
    finally:
        db.close()

if __name__=="__main__":
    main()
