"""Reproducible no-weight baselines. Run only on synthetic development and freeform probes."""
from contract import ROOT, read_split, pretty, encode
from local import rules
from metrics import scores

def run():
    out={}
    for split in ("dev","challenge"):
        rows=read_split(split)
        out[split]={}
        for name,fn in (("identity",lambda x:dict(action="draft",text=x["message"])),("rules",rules)):
            pred=[dict(id=r["id"],raw=encode(fn(r["x"]))) for r in rows]
            result=scores(rows,pred)
            out[split][name]=result
            print(split,name,{k:result[k] for k in ("n","invalid","action_accuracy","macro_f1","checklist_proxy","all_four_actions")})
    (ROOT/"data"/"baseline.json").write_bytes(pretty(out).encode())
if __name__=="__main__":
    run()
