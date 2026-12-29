"""Offline data checks. Features never see family, expected answers or generator condition."""
import math
import re
from collections import Counter, defaultdict
from contract import ROOT, sha, pretty, parse, read_split, check_response, require, encode, projected, flags

def features(r,view):
    x=r["x"]
    msg=x["message"]
    history=x["history"]
    if view=="message":
        s=msg
    elif view=="history":
        s=encode(history)
    elif view=="matched":
        words=set(msg.split())
        s=" ".join(re.sub(r"\(\w+ folder\)", "", e["text"]) for e in history if e["text"].split()[0] in words)
    else:
        s=encode(x)
    tokens=re.findall(r"\w+|[^\s\w]",s.lower())
    return tokens+[a+" "+b for a,b in zip(tokens,tokens[1:])]

def nb_fit(rows,view):
    vocab=set()
    counts=[Counter(),Counter()]
    for r in rows:
        words=features(r,view)
        counts[int(r["y"]["action"]=="draft")].update(words)
        vocab.update(words)
    den=[sum(c.values())+len(vocab) for c in counts]
    weights={w: math.log((counts[1][w]+1)*den[0]/((counts[0][w]+1)*den[1])) for w in vocab}
    return lambda r: int(sum(weights.get(t,0) for t in features(r,view))>0)

def surface(r):
    m=r["x"]["message"]
    h=r["x"]["history"]
    match=[e["text"] for e in h if e["text"].split()[0] in m.split()]
    return (len(h),len(m),len(m.split()),len(encode(h)),sum(len(t.split()) for t in match),
            len(match),sum(e["role"]=="file" for e in h),sum(e["role"]=="assistant" for e in h),
            *[int(w in encode(r["x"]).lower()) for w in ("only","instead","keep","folder","dnt","format","?","use","notes","no ","approved","proposed","ignore")])

def tree_fit(samples,depth=4):
    # Small CART-style tree using only coarse surface features.
    n=len(samples)
    p=sum(y for _,y in samples)
    best=None
    if depth and min(p,n-p)>=10:
        for j in range(len(samples[0][0])):
            hist=defaultdict(lambda:[0,0])
            for row,y in samples:
                hist[row[j]][y]+=1
            a=b=0
            for v in sorted(hist)[:-1]:
                a+=hist[v][0]
                b+=hist[v][1]
                if min(a+b,n-a-b)<20:
                    continue
                gain=p*(n-p)/n-a*b/(a+b)-(p-b)*(n-p-a)/(n-a-b)
                if gain>1e-8 and (best is None or gain>best[0]):
                    best=(gain,j,v)
    if best is None:
        return lambda x: int(2*p>n)
    _,j,v=best
    l=tree_fit([(x,y) for x,y in samples if x[j]<=v],depth-1)
    r=tree_fit([(x,y) for x,y in samples if x[j]>v],depth-1)
    return lambda x: l(x) if x[j]<=v else r(x)

def shortcuts(train,holdouts):
    binary=lambda r:int(r["y"]["action"]=="draft")
    tree=tree_fit([(surface(r),binary(r)) for r in train])
    models={"majority":lambda r:0, "nonempty":lambda r:int(bool(r["x"]["history"])),
            "surface_tree":lambda r:tree(surface(r))}
    models.update({view+"_nb":nb_fit(train,view) for view in ("message","history","matched","both")})
    return {name:{k:round(sum(f(r)==binary(r) for r in rows)/len(rows),6) for k,f in models.items()}
            for name,rows in holdouts.items()}

def audit(root=ROOT/"data"):
    from schemas import schema, validate_record
    doc=schema()
    seen,clusters=set(),set()
    report={}
    contrasts={}
    for split in ("train","dev","test","challenge"):
        rows=read_split(split,root)
        groups=defaultdict(list)
        histories=defaultdict(Counter)
        messages=defaultdict(Counter)
        for r in rows:
            validate_record(r,doc)
            x,y=r["x"],check_response(r["y"])
            require(x==projected(x) and r["id"]==sha(encode(x))[:20],"schema or fingerprint mismatch")
            require(not flags(x,y,r["keep"],r["avoid"]), "inconsistent canonical response")
            key=" ".join(encode(x).casefold().split())
            require(key not in seen,"normalized input duplicated")
            seen.add(key)
            if r["quad"]:
                groups[r["quad"]].append(r)
                histories[encode(x["history"])][y["action"]]+=1
                messages[x["message"]][y["action"]]+=1
        fam={r["family"] for r in rows}
        require(fam.isdisjoint(clusters),"shared family")
        clusters.update(fam)
        for group in groups.values():
            require(len(group)==4 and len({r["x"]["message"] for r in group})==1,"quad mismatch")
            require({r["kind"]:r["y"]["action"] for r in group}==
                    {"sufficient":"draft","missing":"ask","irrelevant":"ask","conflict":"draft"},"incorrect quad")
        require(all(c["ask"]==c["draft"] for table in (histories,messages) for c in table.values()),
                "one-sided surface cue")
        report[split]={"rows":len(rows),"clusters":len(fam),"quads":len(groups),
                       "message_words":[min(len(r["x"]["message"].split()) for r in rows),
                                        max(len(r["x"]["message"].split()) for r in rows)]}
        if split!="challenge":
            require(len(fam)>=120 and len(groups)==len(fam)*4,"insufficient diagnostic coverage")
            contrasts[split]=[r for r in rows if r["quad"]]
    scores=shortcuts(contrasts.pop("train"),contrasts)
    high=max(v for result in scores.values() for v in result.values())
    out={"manifest_sha256":sha((root/"manifest.json").read_bytes()),"coverage":report,
         "quad_action_accuracy":scores,"max_shortcut":high,"cap":0.60,"passed":high<=0.60,
         "scope":"Synthetic binary matched groups only. Empty-history stress and free-form controls are scored separately."}
    (root/"audit.json").write_bytes(pretty(out).encode())
    require(out["passed"], "shortcut cap exceeded")
    return out

if __name__=="__main__":
    print(pretty(audit()))
