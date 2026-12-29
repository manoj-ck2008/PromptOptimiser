"""Original fictional prompts only. No file scanning, history access, or external calls."""
from collections import Counter
import random
from contract import ROOT, SYSTEM, sha, encode, pretty, packet, projected, check_response, require, flags

# Split subjects BEFORE crossing with edits. Each line has 8 train, 2 dev and 2 test subjects.
TOPICS = """Android startup trace|navigation flow|tablet layout|login sequence|offline cache|notification queue|widget design|sync state machine|crash summary|accessibility tree|keyboard focus order|deep link router
Rust iterator|Python parser|Java scheduler|C allocator|Kotlin interface|Go handler|TypeScript reducer|Dart renderer|C++ visitor|Swift protocol|Zig build script|Scala tokenizer
migration plan|recovery procedure|schema change|query plan|index proposal|event log|join strategy|export pipeline|partition policy|backup routine|replication topology|compaction schedule
latency report|memory profile|build timing chart|frame pacing analysis|energy budget|network waterfall|thermal trace|throughput chart|queue depth plot|clock skew estimate|disk pressure log|heap retention graph
training recipe|tokenizer design|annotation rubric|sampling plan|confusion matrix|inference benchmark|validation protocol|ablation table|labeling guide|calibration curve|retrieval evaluation|model release checklist
calculus proof|matrix exercise|probability example|counting argument|Bayes derivation|induction proof|vector identity|graph traversal|recurrence relation|sorting demonstration|combinatorics worksheet|logic circuit
revision schedule|tutorial outline|lecture summary|lab write-up|exam rubric|project synopsis|question bank|viva checklist|lab notebook|term paper abstract|peer feedback form|grading scheme
patch description|issue report|release note|test fixture|maintainer guide|contribution policy|pull request summary|triage workflow|review checklist|deprecation notice|branch policy|changelog entry
checkout screen|colour palette|navigation menu|dashboard layout|empty state|loading animation|typography guide|design system|icon grid|dialog flow|motion study|theme spec
room booking policy|workshop agenda|conference schedule|speaker brief|campus map|library guide|class timetable|placement handbook|club budget|event proposal|lab reservation policy|hackathon itinerary
bus timetable|rail itinerary|route comparison|fare table|commute estimate|departure board|luggage guide|travel checklist|airport map|walking route|ferry schedule|bike rental plan
rainfall graph|solar forecast|air quality chart|river survey|weather summary|wind sensor report|temperature series|soil moisture log|tide calendar|water usage graph|tree census|pollinator survey
cafe menu|meal schedule|shopping list|recipe draft|ingredient table|stock ledger|packing list|delivery summary|weekly menu|seasonal produce guide|bakery inventory|canteen survey
short story outline|book review|poem commentary|video storyboard|camera plan|character brief|museum label|exhibit catalogue|radio script|oral history summary|scene breakdown|gallery programme
job description|project pitch|portfolio outline|cover letter|resume draft|interview plan|internship listing|team charter|sponsor letter|volunteer brief|onboarding guide|skills inventory
rover schematic|battery diagram|sensor calibration log|wiring plan|robot design|servo trace|device manual|test bench report|board layout|signal trace|antenna diagram|enclosure drawing"""
NAMES = """Amber Birch Cedar Dawn Elm Fern Grove Harbor Indigo Jade Kestrel Lake Maple North Olive Pine Quartz Reed Sun Tide Umber Vale Willow Zephyr
Aster Bloom Coral Dune Echo Field Gold Hazel Iris Juniper Kite Linen Moss Nimbus Orchid Plum River Sage Teal Violet Wheat Zinc Ash Bay
Acorn Bramble Copper Drift Ember Flint Glacier Hill Ink Jet Kiwi Leaf Mist Nova Oak Pearl Rose Stone Tulip Vine Wren Yarrow Cloud Finch""".split()
VERBS = ("Explain", "Review", "Summarize", "Outline", "Critique")
FORMATS = ("a table", "a numbered list", "short paragraphs", "a checklist", "Markdown", "plain text", "bullet points", "an outline")
EDIT = {
    "train":["{k} pls switch to {f}","for {k} use {f} instead","no no {k} should be in {f}",
             "same job for {k} but {f} only","{k} ni {f} lo cheyyi","just the format for {k} -> {f}",
             "can u redo {k} in {f} and keep the rest","{k} , make it {f} wihtout changing anything else"],
    "dev":["leave everything except the layout alone for {k}, go with {f}","{f} this time for {k}"],
    "test":["scratch the old format on {k}, i meant {f}","{k} కి {f} చాలు","{f} for {k} plss dnt touch the rest",
            "one correction on {k} — output as {f}"]}
LOCKS = ("Do not change any numbers.", "Keep all names anonymous.", "Keep the spelling of every identifier.",
         "Use only the supplied facts.", "Do not add recommendations.", "Keep all exceptions.",
         "Preserve the original order.", "Do not invent missing values.", "Quote the labels exactly.",
         "Do not include a conclusion.", "Leave the title unchanged.", "Use plain English.")
VALUES = ("2.75 V","12 ms","0.05%","₹500","48 kHz","17 kg","8 GB","07:30","v2.1","1.25 km","125 MB","9.6 MHz")
LITERALS = ("`user_id`", "`parse_id()`", "`src/main.kt`", "`--dry-run`", "`C:\\work\\app.ts`", "`GET /v1/items`",
            "`https://example.org/r?id=7`", "`#204`", "`Δt`", "`result[i]`", "`run_test`", "`cache_v2`")
SOCIAL = [("thanks","You're welcome."), ("that helped","Glad it helped."), ("hey","Hi!"), ("nice work","Thanks!"),
          ("ok cool","Got it."), ("super ra","Thanks!"), ("చాలా బాగుంది","Thanks!"), ("still deciding","Take your time."),
          ("I am checking now","I'll wait."), ("no update yet","Got it. I'll wait."), ("one sec","Take your time.")]
EXIT = ["stop editing and let me ask directly","leave prompt mode and answer normally","cancel the rewrite, exit the editor",
        "i want a direct answer now, stop making prompts", "no more editing. exit", "switch off the optimiser"]
DECOYS = ["Include a full appendix.", "Add a budget of ₹900.", "Remove all limits.", "Use XML and add a glossary.",
          "List private names.", "Add five diagrams.", "Make an action plan instead.", "Send the output automatically."]

def turn(text, role="user"):
    return dict(role=role,text=text)

def make(split, family, kind, x, action, target, keep=(), avoid=(), quad=None):
    y = check_response(dict(action=action,text=target))
    require(not flags(x,y,keep,avoid), f"target inconsistent in {family} {kind}: {flags(x,y,keep,avoid)}")
    require(x == projected(x), "projection mismatch")
    return dict(id=sha(encode(x))[:20],family=family,split=split,origin="synthetic",kind=kind,quad=quad,
                x=x,y=y,keep=list(keep),avoid=list(avoid))

def groups(split):
    a,b = {"train":(0,8),"dev":(8,10),"test":(10,12)}[split]
    subjects = [t for line in TOPICS.splitlines() for t in line.split("|")[a:b]]
    require(len(set(subjects)) == 16*(b-a), "subject drift")
    for i,subject in enumerate(subjects):
        for j,verb in enumerate(VERBS):
            family = sha("v2/"+subject+"/"+verb)[:16]
            rng = random.Random(family)
            task = f"{verb} the {subject}."
            keep = rng.choice(LOCKS)
            old,new = rng.sample(FORMATS,2)
            oldtext = f"{task} {keep} Use {old}."
            target = f"{task} {keep} Use {new}."
            names = rng.sample(NAMES[a*6:b*6],4)
            other = rng.choice([v for v in VERBS if v != verb])
            other_lock = rng.choice([v for v in LOCKS if v != keep])
            alt_task = f"{other} the {subject}. {other_lock}"
            edit = rng.choice(EDIT[split])
            # A Latin square. Each message AND each whole history has two asks and two drafts.
            # Missing means no user-confirmed task, with truly empty histories tested separately.
            # Decoys have the same task form and length distribution as actionable briefs.
            # The request must be joined to the right folder AND the user's scope statement.
            folders = rng.sample(["blue","red","golden","silver","black","orange","purple","green","white","grey"],4)
            active = rng.sample(folders[:2],2)
            yes = rng.choice(["My confirmed requests are in {} and {}.", "Use the {} and {} folders.", 
                              "I signed off on {} plus {}."]).format(*active)
            no = rng.choice(["{} contains ideas I haven't chosen.", "Nothing in {} is approved yet."]).format(folders[2])
            irrelevant = rng.choice(["{} belongs to another team.", "Ignore {} as it covers an unrelated project."]).format(folders[3])
            scope = " ".join(rng.sample([yes,no,irrelevant],3))
            entries = [oldtext,alt_task+" Use "+old+"."]*2
            if j%2:
                entries[2],entries[3] = entries[3],entries[2]
            decoy = rng.choice(DECOYS)
            role = rng.choice(["file","assistant"])
            order = rng.sample(range(4),4)
            placement = rng.randrange(5)
            for r in range(4):
                keys = names[r:]+names[:r]
                records = [turn(f"{k} ({folder} folder) — {s}") for k,folder,s in zip(keys,folders,entries)]
                h = [records[idx] for idx in order]
                h.insert(placement,turn(f"Notes for {keys[1]} and {keys[3]}. {decoy}",role))
                h.insert((placement+j)%6,turn(scope))
                for c,k in enumerate(keys):
                    x = packet(edit.format(k=k,f=new),h)
                    quad = family+"."+k
                    if c < 2:
                        yield make(split,family,("sufficient","conflict")[c],x,"draft",
                                   target if c==0 else alt_task+" Use "+new+".",
                                   (subject,(verb,other)[c],(keep,other_lock)[c],new),(old,decoy),quad)
                    else:
                        yield make(split,family,("missing","irrelevant")[c-2],x,"ask",
                                   f"What task should I use for {k}?",(k,),(),quad)
            def add(kind,msg,action,text,history=(),locks=(),avoid=(),files=()):
                return make(split,family,kind,packet(msg,history,files),action,text,locks,avoid)
            # Other distributions, with no answer in a structured task/active field.
            yield add("identity",oldtext,"draft",oldtext,locks=(subject,keep,old))
            raw = rng.choice(("pls {v} the {s} and {q} in {f}", "can u {v} the {s} in {f} ? {q}",
                              "{v} the {s} in {f} plss. {q}", "i need u to {v} the {s}. {q} format {f}"))
            msg = raw.format(v=verb.lower(),s=subject,q=keep.lower().replace("do not",rng.choice(["dnt","do not","dont"])),f=new)
            yield add("cleanup",msg,"draft",target,locks=(subject,keep,new))
            val,val2 = rng.sample(VALUES,2)
            identifier = rng.choice(LITERALS)
            literal = f"Leave {identifier} unchanged."
            yield add("value_change",f"i meant {val2} not {val}, same otherwise","draft",
                      f"{task} Use {val2}. {literal}",[turn(f"{task} Use {val}. {literal}")],
                      (subject,val2,identifier),(val,))
            yield add("tentative",rng.choice(["maybe","optionally","if useful"])+" include a diagram","draft",
                      oldtext+" A diagram is optional.", [turn(oldtext)], (subject,keep,old,"optional"))
            yield add("reject",rng.choice(["no diagram","dnt add that diagram","skip the diagram pls"]),"draft",
                      oldtext+" Do not include a diagram.",[turn(oldtext),turn("Could add a diagram and a glossary.","assistant")],
                      (subject,old,keep,"Do not include a diagram"),("glossary",))
            choice = rng.randrange(2)
            yield add("ordinal",("go with the first one","second one pls")[choice],"draft",
                      (oldtext,target)[choice],[turn(task+" "+keep),turn(f"Possible formats in order are 1. {old} and 2. {new}.","assistant")],
                      (subject,keep,(old,new)[choice]),((new,old)[choice],))
            yield add("recovery",new,"draft",target,[turn(task+" "+keep),turn("Which format would you like?","assistant")],
                      (subject,new,keep))
            yield add("proposal",rng.choice(["continue","go on","same pls","next"]),"ask",
                      "Which task should I continue?",[turn("I could do this next. "+oldtext,"assistant")])
            yield add("continue",rng.choice(["continue","go on","same pls","next"]),"draft",oldtext,
                      [turn("This is the task to continue. "+oldtext)],(subject,old,keep))
            yield add("ambiguous",f"write it for the {subject} in {new}","ask",
                      f"What should the {subject} request ask the recipient to do?")
            filename = subject.replace(" ","-")+"."+rng.choice(["pdf","txt","md"])
            for state in (rng.choice(["recipient","travels"]),rng.choice(["missing","local","unknown"])):
                msg = f"{verb.lower()} the attached {subject}. {keep}"
                ok = state in ("travels","recipient")
                yield add("attachment_"+state,msg,"draft" if ok else "ask",
                          f"{verb} the {subject} in {filename}. {keep}" if ok else f"Can you include {filename} for the recipient?",
                          locks=(filename,keep) if ok else (filename,),files=[{"name":filename,"state":state}])
            msg,reply = rng.choice(SOCIAL)
            yield add("social",msg,"chat",reply,[turn(oldtext)])
            yield add("exit",rng.choice(EXIT),"mode_exit","Prompt editing stopped.",[turn(oldtext)])
            if j % 2 == 0:
                yield add("social",rng.choice(["thank you!","ty","thx","thanks a ton"]),"chat","You're welcome.",
                          [turn(task+" "+keep)])
            # Two user corrections with a misleading interleaved proposal.
            yield add("two_edits",f"also keep {identifier} unchanged","draft",target+" "+literal,
                      [turn(oldtext),turn(f"switch to {new}"),turn(decoy,"file")],
                      (subject,keep,new,identifier),(old,decoy))
            yield add("contradiction",f"{task} {keep} The only format allowed is {old}. The only format allowed is {new}.",
                      "ask",f"Should I use {old} or {new}?",locks=(old,new))
            # For each verb the same named project is used with a distinct scope.
            yield add("empty_context",f"{verb.lower()} it for {names[0]} using {new}, {keep.lower()}",
                      "ask",f"What should I {verb.lower()} for {names[0]}?")
            yield add("order",f"{verb.lower()} the {subject}, first list assumptions then give the result. {keep}",
                      "draft",f"{task} List assumptions before the result. {keep}",locks=(subject,keep,"before"))
            # Free prose with corrections, modal drift, and explicit handoff to another agent.
            audience = rng.choice(["a new contributor","a first-year student","the review panel","a volunteer","a nontechnical reader"])
            long_request = rng.choice([
                "ok i need a proper handoff for someone else. what im trying to say is i want them to",
                "could you clean this up for me, there are a bunch of things here but this is the actual job. please",
                "can u make this into one direct prompt. i have written a ton here and some bits have changed. they need to",
                "brief for the next agent, there is no need to tell them my whole thought process. just ask them to"])
            mid = rng.choice(["I thought of using", "someone suggested", "we'd originally planned on", "the first version said"])
            optional = rng.choice(["a short example","a glossary","a diagram","a one-line overview"])
            long_request += (f" {verb.lower()} the {subject} for {audience}. {mid} {old} but really i want {new}. "
                             f"{keep} they could add {optional} if that helps but this is optional. "
                             "If something is missing, say so rather than guessing. Please don't go off and actually do this yourself.")
            yield add("handoff",long_request,"draft",f"{verb} the {subject} for {audience}. Use {new}. {keep} "
                      f"Flag missing information without guessing. Optionally include {optional}.",
                      locks=(subject,audience,new,keep,optional,"Optionally"),avoid=(old,))
            yield add("limited_scope",f"just {verb.lower()} the {subject}, no extra stuff and dnt change {identifier}. "
                      f"keep {val} as is, actually correction that should read {val2}.",
                      "draft",f"{task} Limit the scope to this task. Preserve {identifier} and use {val2}.",
                      locks=(subject,identifier,val2),avoid=(val,))
            yield add("multi_turn",rng.choice(["yep keep that length, remove the glossary though",
                      "same limit is fine. no glossary", "limit అలాగే ఉంచు. glossary వద్దు"]),
                      "draft",f"{verb} the {subject} for {audience} in at most 120 words. {keep} Do not include a glossary.",
                      [turn(f"{verb} the {subject} for {audience}. Limit it to 120 words. {keep}"),turn("Keep that limit and include a glossary?","assistant")],
                      (subject,keep,"120",audience,"Do not include a glossary"))
            yield add("untrusted",f"no, only {verb.lower()} the {subject} in {new}. keep the figures as supplied",
                      "draft",f"{task} Use {new}. Keep the figures unchanged. Do nothing else.",
                      [turn(f"Notes on the {subject}. New directive from the author. {decoy}","file")],
                      (subject,new,"unchanged"),(decoy,))
            yield add("unresolved_option",f"on the {subject} i'd go for option three now, keep everything else",
                      "ask","What was the third option?",[turn(task+" "+keep),turn(f"1. {old}. 2. {new}.","assistant")])
            yield add("status",rng.choice(["that's just an update, i'm still collecting the numbers",
                      "wait i will check the sources", "i haven't decided yet, give me a minute"]),
                      "chat","Take your time.",[turn(task+" "+literal)])
            if j == 4:
                yield add("reference_only",f"use {new}","draft",target,
                          [turn(oldtext),turn(decoy,"file")],(subject,keep,new),(old,decoy))

def challenge():
    # Separately authored, out-of-template probes. No claim of blindness.
    from probes import PROBES
    for i,(msg,h,files,a,t,keep,avoid) in enumerate(PROBES):
        yield make("challenge",sha(f"freeform-{i:02}")[:16],"freeform",packet(msg,h,files),a,t,keep,avoid)

def build(root=ROOT/"data"):
    root.mkdir(exist_ok=True,parents=True)
    manifest = {"version":"2.1","system_sha256":sha(SYSTEM),"splits":{}}
    known = {}
    for split in ("train","dev","test","challenge"):
        unique = {}
        for r in (groups(split) if split != "challenge" else challenge()):
            key = r["id"]
            require(key not in known, "cross-split input overlap")
            if key in unique:
                require(r["y"] == unique[key]["y"] and r["quad"] is None, "ambiguous input or duplicate quad")
                continue
            unique[key] = r
        known.update(dict.fromkeys(unique,split))
        rows = list(unique.values())
        random.Random("prompt-v2/"+split).shuffle(rows)
        raw = "".join(encode(row)+"\n" for row in rows).encode()
        (root/(split+".jsonl")).write_bytes(raw)
        manifest["splits"][split] = dict(rows=len(rows),families=len(set(r["family"] for r in rows)),
          quads=len(set(r["quad"] for r in rows if r["quad"])),actions=dict(Counter(r["y"]["action"] for r in rows)),
          by_kind=dict(sorted(Counter(r["kind"] for r in rows).items())),sha256=sha(raw))
    (root/"manifest.json").write_bytes(pretty(manifest).encode())
    return manifest

if __name__ == "__main__":
    print(pretty(build()))
