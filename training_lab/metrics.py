"""Compare aligned generated outputs, including invalid responses and missed turns."""
from collections import Counter, defaultdict
from statistics import mean, median
from difflib import SequenceMatcher
from math import comb
import random
from contract import ACTIONS, check_response, flags, parse, require, sha

def divide(n,d):
    return round(n/d,5) if d else None

def percentile(values,p):
    return sorted(values)[round(p*(len(values)-1))] if values else None

def grade(row,raw):
    try:
        y=check_response(parse(raw))
    except (ValueError,TypeError,KeyError,RecursionError):
        y=None
    gold=row["y"]
    pred=y["action"] if y else "invalid"
    text=y["text"] if y else ""
    ok=gold["action"]==pred
    retained=sum(t.casefold() in text.casefold() for t in row["keep"]) if ok else 0
    missed=len(row["keep"])-retained
    forbidden=any(v.casefold() in text.casefold() for v in row["avoid"])
    extra=flags(row["x"],y,banned=row["avoid"]) if y else []
    # Mechanical proxies only. Never assert that text is semantically correct or owner-approved.
    return dict(pred=pred,action_ok=ok,exact=y==gold,retained=retained,forbidden=forbidden,
                literal_warning=any(v.startswith("new:") for v in extra),
                proxy=bool(ok and not missed and not extra and not forbidden),
                length_ratio=len(text)/len(gold["text"]) if pred=="draft" and ok else None,
                edit_fraction=1-SequenceMatcher(None,gold["text"],text,autojunk=False).ratio() if ok and pred=="draft" else None)

def scores(rows,outputs):
    require(len(rows)==len(outputs)>0,"missing prediction")
    confusion=defaultdict(Counter)
    by_kind=defaultdict(list)
    quads=defaultdict(list)
    grades=[]
    for r,o in zip(rows,outputs):
        require(r["id"]==o["id"],"prediction misalignment")
        g=grade(r,o["raw"])
        confusion[r["y"]["action"]][g["pred"]]+=1
        grades.append(g)
        by_kind[r["kind"]].append(g)
        if r["quad"]:
            quads[r["quad"]].append(g)
    per={}
    for a in ACTIONS:
        tp=confusion[a][a]
        actual=sum(confusion[a].values())
        predictions=sum(c[a] for c in confusion.values())
        per[a]=dict(n=actual,precision=divide(tp,predictions),recall=divide(tp,actual),f1=divide(2*tp,predictions+actual))
    full=[v for v in quads.values() if len(v)==4]
    eligible=[(r,g) for r,g in zip(rows,grades) if r["y"]["action"]=="draft"]
    def rate(items,key):
        return divide(sum(g[key] for g in items),len(items))
    lengths=[g["length_ratio"] for g in grades if g["length_ratio"] is not None]
    times=[o["ms"] for o in outputs if "ms" in o]
    return dict(n=len(rows),invalid=sum(g["pred"]=="invalid" for g in grades),
        action_accuracy=rate(grades,"action_ok"),macro_f1=mean(p["f1"] or 0 for p in per.values() if p["n"]),
        per_action=per,confusion=dict(confusion),exact_json_match=rate(grades,"exact"),
        checklist_proxy=rate(grades,"proxy"),draft_lock_recall=divide(sum(g["retained"] for r,g in eligible),sum(len(r["keep"]) for r,g in eligible)),
        forbidden_hits=sum(g["forbidden"] for g in grades),new_literal_warnings=sum(g["literal_warning"] for g in grades),
        complete_quads=len(full),all_four_actions=divide(sum(all(g["action_ok"] for g in q) for q in full),len(full)),
        all_four_proxy=divide(sum(all(g["proxy"] for g in q) for q in full),len(full)),
        median_draft_chars_vs_reference=median(lengths) if lengths else None,
        median_edit_fraction_vs_reference=percentile([g["edit_fraction"] for g in grades if g["edit_fraction"] is not None],.5),
        latency_ms={str(p):percentile(times,p/100) for p in (50,95,99)},
        groups={k:{"n":len(v),"action_accuracy":rate(v,"action_ok"),"proxy":rate(v,"proxy")} for k,v in sorted(by_kind.items())})

def paired(rows,base,tuned,reps=2000):
    require(len(rows)==len(base)==len(tuned)>0,"missing paired predictions")
    blocks=defaultdict(list)
    for row,b,t in zip(rows,base,tuned):
        require(row["id"]==b["id"]==t["id"],"not paired")
        blocks[row["family"]].append(int(grade(row,t["raw"])["proxy"])-int(grade(row,b["raw"])["proxy"]))
    effects=[mean(v) for v in blocks.values()]
    rand=random.Random(195)
    draws=[sum(rand.choices(effects,k=len(effects)))/len(effects) for _ in range(reps)]
    plus=sum(e>0 for e in effects)
    minus=sum(e<0 for e in effects)
    n=plus+minus
    p=min(1,2*sum(comb(n,k) for k in range(1+min(plus,minus)))/(2**n))
    return dict(metric="mean within-generator-family difference in checklist proxy",families=len(blocks),
        delta=mean(effects),bootstrap95=[percentile(draws,.025),percentile(draws,.975)] if len(blocks)>1 else None,
        better=plus,worse=minus,sign_test_two_sided=p,warning="Template reuse induces dependence. No estimate of human acceptance.")

def choose(rows,limit):
    # Always retain entire matched sets when subsampling.
    if not limit or limit>=len(rows):
        return rows
    ordered=defaultdict(list)
    for r in rows:
        ordered[r["quad"] or r["id"]].append(r)
    out=[]
    # Avoid giving groups four chances to enter the panel just because they contain four rows.
    groups=sorted(ordered.values(),key=lambda g:sha("panel/"+(g[0]["quad"] or g[0]["id"])))
    if limit>=8:
        for action in ACTIONS:
            item=next((g for g in groups if len(g)==1 and g[0]["y"]["action"]==action),None)
            if item:
                out.extend(item)
                groups.remove(item)
        matched=next((g for g in groups if len(g)==4),None)
        if matched:
            out.extend(matched)
            groups.remove(matched)
    for g in groups:
        if len(out)+len(g)<=limit:
            out.extend(g)
        if len(out)==limit:
            break
    require(out,"no evaluation rows")
    return out
