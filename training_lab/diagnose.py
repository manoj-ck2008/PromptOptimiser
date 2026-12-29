"""Measure dataset repetition and the limits of a matched-only shortcut gate."""
import math
import re
from collections import Counter,defaultdict
from contract import ROOT,read_split,pretty,encode,ACTIONS

def words(row):
    msg=row["x"]["message"].casefold()
    return re.findall(r"[^\W_]+|\S",msg)

def diagnose():
    train=read_split("train")
    dev=read_split("dev")
    bags={a:Counter() for a in ACTIONS}
    priors=Counter()
    for r in train:
        y=r["y"]["action"]
        priors[y]+=1
        bags[y].update(words(r))
    vocab=set.union(*(set(c) for c in bags.values()))
    log_prior={a:math.log(priors[a]/len(train)) for a in ACTIONS}
    denom={a:sum(bags[a].values())+len(vocab) for a in ACTIONS}
    results=defaultdict(list)
    for r in dev:
        terms=[w for w in words(r) if w in vocab]
        y=max(ACTIONS,key=lambda a:log_prior[a]+sum(math.log((bags[a][w]+1)/denom[a]) for w in terms))
        right=y==r["y"]["action"]
        for k in ("all","quads" if r["quad"] else "controls"):
            results[k].append(right)
    def drafts(rows):
        return {r["y"]["text"] for r in rows if r["y"]["action"]=="draft"}
    def messages(rows):
        return {r["x"]["message"] for r in rows}
    report=dict(train_distinct_messages=len(messages(train)),train_distinct_targets=len({encode(r["y"]) for r in train}),
                train_distinct_draft_texts=len(drafts(train)),shared_messages_train_dev=len(messages(train)&messages(dev)),
                shared_draft_texts_train_dev=len(drafts(train)&drafts(dev)),
                dev_four_class_message_only_nb={k:{"n":len(v),"accuracy":sum(v)/len(v)} for k,v in results.items()})
    (ROOT/"data"/"diversity.json").write_bytes(pretty(report).encode())
    return report
if __name__=="__main__":
    print(pretty(diagnose()))
