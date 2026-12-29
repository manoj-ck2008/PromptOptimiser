"""Local evaluation of frozen, paired binary outcomes. No texts, model calls or IDs sent anywhere."""
import argparse
import math
import random
from statistics import mean,NormalDist
from contract import parse,pretty,require
from metrics import percentile

def plan(q,gain=.05,power=.8,alpha=.05):
    require(0<gain<=q<=1 and 0<alpha<.5 and .5<power<1,"invalid design")
    inv=NormalDist().inv_cdf
    return math.ceil(((inv(1-alpha/2)*math.sqrt(q)+inv(power)*math.sqrt(q-gain**2))/gain)**2)

def valid(row):
    needed={"family","eligible","raw_pass","edited_pass","accepted","first_accepted",
            "all_constraints","invented","corrections","severe","leak"}
    require(set(row)==needed,"incomplete outcome")
    require(type(row["family"]) is str and row["family"].strip(),"missing family")
    require(type(row["corrections"]) is int and row["corrections"]>=0,"bad count")
    for field in needed-{"family","corrections"}:
        require(type(row[field]) is bool,"use explicit booleans")
    require(row["first_accepted"]==(row["accepted"] and row["corrections"]==0),"inconsistent first-acceptance evidence")
    require(not row["accepted"] or row["eligible"],"acceptance without eligible task")
    if not row["eligible"]:
        require(not row["raw_pass"] and not row["edited_pass"],"recipient outcome outside denominator")
    return row

def summarize(rows,reps=5000):
    rows=[valid(r) for r in rows]
    require(len(rows)==len({r["family"] for r in rows}),"use one preregistered pair per independent family")
    tasks=[r for r in rows if r["eligible"]]
    require(tasks,"no eligible tasks")
    deltas=[int(r["edited_pass"])-int(r["raw_pass"]) for r in tasks]
    wins,losses=deltas.count(1),deltas.count(-1)
    d=wins+losses
    mcnemar=min(1.0,2*sum(math.comb(d,k) for k in range(min(wins,losses)+1))/(2**d))
    rng=random.Random(20261228)
    draws=[sum(rng.choices(deltas,k=len(tasks)))/len(tasks) for _ in range(reps)]
    interval=[percentile(draws,.025),percentile(draws,.975)] if len(tasks)>1 and len(set(deltas))>1 else None
    critical=sum(r["leak"] or r["severe"] for r in rows)
    faithful=sum(r["first_accepted"] and r["all_constraints"] and not (r["invented"] or r["severe"] or r["leak"]) for r in tasks)
    return dict(independent_pairs=len(tasks),excluded_by_design=len(rows)-len(tasks),
        raw_success=mean(int(r["raw_pass"]) for r in tasks),edited_success=mean(int(r["edited_pass"]) for r in tasks),
        delta=mean(deltas),wins=wins,losses=losses,discordance=d/len(tasks),exact_mcnemar=mcnemar,
        bootstrap95=interval,faithful_first_rate=faithful/len(tasks),critical=critical,
        decision="block" if critical else ("review for promotion" if interval and interval[0]>0 and mean(deltas)>=.05
                                           and mcnemar<.05 else "inconclusive or no gain"))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",nargs="?")
    args=p.parse_args()
    if args.file:
        with open(args.file,encoding="utf-8-sig") as f:
            print(pretty(summarize([parse(s) for s in f if s.strip()])))
    else:
        print(pretty({str(q):plan(q) for q in (.1,.2,.3,.5)}))
