"""Manual, keyboard-driven editor. Nothing in a prompt is ever executed."""
import argparse
import difflib
from pathlib import Path
import re
import sys
import time
from contract import (ROOT, LITERAL, encode, pretty, parse, projected, check_response, require,
                      flags, prefix, scrub, valid_text, CONTROL)
from store import Store

def rules(x):
    """A conservative fixture and copy-through baseline. It is deliberately small."""
    msg=x["message"].strip()
    context=[e["text"] for e in x["history"] if e["role"] in ("user","draft")]
    if re.fullmatch(r"(?:thanks|thank you|ok|nice|cool|ty|looks good|great|sounds good)[. !]*",msg,re.I):
        return {"action":"chat","text":"Got it."}
    if re.search(r"\b(?:exit (?:prompt )?mode|stop editing|leave prompt mode|exit the editor)\b",msg,re.I):
        return {"action":"mode_exit","text":"Prompt editing stopped."}
    for item in x["attachments"]:
        if item["state"] not in ("recipient","travels") and (item["name"] in msg or re.search(r"attach|screenshot|file",msg,re.I)):
            return {"action":"ask","text":"Can the recipient access the referenced attachment?"}
    revise=re.fullmatch(r"(?:no,? |actually |same but )?(?:use |make it |switch to )?(a table|a checklist|a numbered list|plain text|Markdown|JSON|bullet points)(?: instead| only)?[.!]*",msg,re.I)
    if revise:
        if not context:
            return {"action":"ask","text":"Which task should I reformat?"}
        old=context[-1]
        fmt=r"(?:a table|a checklist|a numbered list|plain text|Markdown|JSON|bullet points)"
        text,n=re.subn(r"\bUse "+fmt+r"\.",lambda _:f"Use {revise[1]}.",old,flags=re.I)
        if n==0:
            if re.search(fmt,old,re.I):
                return {"action":"ask","text":"Which part of the current draft should I reformat?"}
            text=old+" Use "+revise[1]+"."
    elif re.fullmatch(r"continue|next|go on",msg,re.I):
        if not context:
            return {"action":"ask","text":"Which task should I continue?"}
        text=context[-1]
    elif re.search(r"\b(the (first|second|third) one|same as before|redo it)\b",msg,re.I):
        return {"action":"ask","text":"Which task or option do you mean?"}
    else:
        text=msg
    return {"action":"draft","text":text}

class LocalModel:
    def __init__(self,folder,adapter=None):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        from pathlib import Path
        require(Path(folder).is_dir(),"give a local model directory")
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.tok=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,
            use_safetensors=True,torch_dtype=torch.float16 if self.device=="cuda" else torch.float32).to(self.device)
        if adapter:
            from peft import PeftModel
            require((adapter/"adapter_model.safetensors").is_file(),"missing adapter safetensors")
            self.model=PeftModel.from_pretrained(self.model,str(adapter),local_files_only=True,is_trainable=False)
        self.model.eval()

    def count(self,x):
        return len(prefix(self.tok,x))

    def __call__(self,x):
        import torch
        toks=torch.tensor([prefix(self.tok,x)],device=self.device)
        with torch.inference_mode():
            output=self.model.generate(toks,attention_mask=torch.ones_like(toks),max_new_tokens=256,
                do_sample=False,temperature=None,top_k=None,top_p=None,pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,max_time=90)
        generated=output[0,toks.shape[1]:].tolist()
        require(generated and generated[-1]==self.tok.eos_token_id,"incomplete generation. Review manually.")
        return check_response(parse(self.tok.decode(generated[:-1],skip_special_tokens=False)))

def warnings(x,y,locks=()):
    result=flags(x,y,locks)
    if y["action"]=="draft":
        current=x["message"]
        text=y["text"]
        for v in LITERAL.findall(current):
            if v.rstrip(".,") not in text:
                result.append("check changed literal "+v)
        for pattern in (r"\b(no|not|never|without|dont|don't|dnt|exclude|avoid)\b",r"\b(optional|optionally|maybe|could)\b"):
            if re.search(pattern,current,re.I) and not re.search(pattern,text,re.I):
                result.append("check negation or optionality")
        if re.search(r"\b(it|these|that one|the previous|the same one)\b",text,re.I):
            result.append("check unresolved references")
    return result

def demo():
    s=Store()
    try:
        prev="Review the queue. Keep `push_id()` unchanged. Use a table."
        x,info=s.compile("actually use a checklist",[dict(role="user",text=prev)],budget=4096)
        reply=check_response(rules(x))
        print("Offline rule fixture. No generation model loaded.")
        print(pretty(reply))
        v=s.transition("sample",0,"draft",reply)
        old=s.head("sample")
        v2=s.transition("sample",v,"draft",dict(text=reply["text"]+" Do not edit code."))
        try:
            s.transition("sample",v,"accept",digest=old["digest"])
        except ValueError as exc:
            print("Correctly rejected stale acceptance",exc)
        else:
            raise RuntimeError("stale approval was accepted")
        s.transition("sample",v2,"accept",digest=s.head("sample")["digest"])
        print("Accepted demo text",s.accepted("sample"))
        s.forget("sample")
    finally:
        s.close()

def interact(s,args):
    require(not args.adapter or args.model,"adapter needs a model")
    if getattr(args, "ollama", None):
        from runtime_client import OllamaClient
        runner=OllamaClient(model=args.ollama, base_url=args.ollama_url)
    elif getattr(args, "llama_server", None):
        from runtime_client import LlamaServerClient
        runner=LlamaServerClient(base_url=args.llama_server)
    elif args.model:
        runner=LocalModel(args.model,args.adapter)
    else:
        runner=rules
    if getattr(args, "ollama", None):
        print(f"Ollama model: {args.ollama} ({args.ollama_url})")
    elif getattr(args, "llama_server", None):
        print(f"llama-server: {args.llama_server}")
    else:
        print("Local model" if args.model else "Offline rule baseline. Handles simple format changes, otherwise often copies the input.")
    print("Session retained locally." if args.retain else "Memory only. Close to discard.")
    print("Enter a task or /quit, /restart, /withdraw, /forget, /show. Press Enter after each.")
    history=[dict(role="user",text=p) for p in args.prior]
    files=[dict(name=v.rsplit("=",1)[0],state=v.rsplit("=",1)[1]) for v in args.file if "=" in v]
    require(len(files)==len(args.file),"pass --file name=state")
    last=s.head(args.session)
    version=last["id"] if last else 0
    if last:
        print("Stored session",version,last["kind"],"Use /restart to begin without prior drafts.")
        if last["kind"]=="draft":
            history.append(dict(role="draft",text=parse(last["payload"])["text"]))
        elif last["kind"]=="accepted":
            history.append(dict(role="user",text=s.accepted(args.session)))
        elif last["kind"]=="ask":
            history.extend(parse(last["payload"]).get("visible",[]))
    while True:
        msg=input("\nRequest > ").strip()
        if msg=="/quit":
            return
        if msg=="/show":
            print(pretty(history))
            continue
        if msg=="/forget":
            s.forget(args.session)
            return
        if msg in ("/restart","/withdraw"):
            version=s.transition(args.session,version,"restart" if msg=="/restart" else "withdrawn")
            history=[]
            files=[]
            continue
        if not msg:
            continue
        removed=[]
        while True:
            x,report=s.compile(msg,history,files,args.topic,removed,args.budget,
                               runner.count if args.model else None,search=args.search)
            print("Visible evidence and scope")
            print(pretty(report),pretty(x))
            if "[REDACTED]" in encode(x):
                print("Sensitive content detected. Rephrase with neutral placeholders.")
                decision="skip"
                break
            decision=input("Enter to edit, -topic to remove a note, skip to cancel > ")
            if decision.startswith("-"):
                removed.append(decision[1:])
                continue
            break
        if decision or any(t in args.topic and t not in removed for t,_ in report["omitted"]):
            print("Skipped. Check missing or oversized topics before continuing.")
            continue
        ids=[e["id"] for e in report["used"]]
        if ids and not set(ids)<={n["id"] for n in s.active()}:
            print("A source changed. Review again.")
            continue
        start=time.perf_counter()
        try:
            y=check_response(runner(projected(x)))
        except (ValueError,RuntimeError) as exc:
            print("No valid result. No retry or external fallback.",type(exc).__name__)
            continue
        print("Response time in ms",round(1000*(time.perf_counter()-start)))
        print(y["action"],y["text"])
        if y["action"]=="chat":
            continue
        if y["action"]=="mode_exit":
            s.transition(args.session,version,"mode_exit")
            return
        history.append(dict(role="user",text=x["message"]))
        if y["action"]=="ask":
            history.append(dict(role="assistant",text=y["text"]))
            version=s.transition(args.session,version,"ask",dict(text=y["text"],visible=history),ids)
            continue
        prior=next((e["text"] for e in reversed(history) if e["role"]=="draft"),msg)
        while True:
            issues=warnings(x,y,args.lock)
            print("Changes"," ".join(difflib.ndiff(prior.split(),y["text"].split())))
            version=s.transition(args.session,version,"draft",y,ids)
            print("Draft",version,y["text"],"\nSHA-256",sha_text:=s.head(args.session)["digest"])
            if issues:
                print("Review required",issues)
            cmd=input("accept, edit, discard, or Enter to revise > ").strip()
            if cmd=="edit":
                prior=y["text"]
                y=check_response({"action":"draft","text":input("Full corrected wording > ")})
                continue
            if cmd=="discard":
                version=s.transition(args.session,version,"withdrawn")
                history=[]
                print("Withdrawn. Type /restart before another request.")
                break
            if cmd=="accept" and not issues:
                version=s.transition(args.session,version,"accept",digest=sha_text)
                print("Accepted wording only. No task executed.\n"+s.accepted(args.session))
                return
            if issues and cmd=="accept":
                print("Acceptance blocked. Correct flagged text or revise the request.")
            history.append(dict(role="draft",text=y["text"]))
            break

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["demo","edit","note","revoke","list","forget","export"])
    for key,default in (("project","demo"),("branch","main"),("session","default")):
        p.add_argument("--"+key,default=default)
    p.add_argument("--retain",action="store_true",help="Opt in to on-disk session storage on this machine")
    p.add_argument("--search",action="store_true")
    for key in ("prior","file","topic","lock"):
        p.add_argument("--"+key,action="append",default=[])
    p.add_argument("--budget",type=int,default=4096)
    p.add_argument("--model",type=Path)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--ollama",help="Local Ollama model name (e.g. prompt-optimiser)")
    p.add_argument("--ollama-url",default="http://127.0.0.1:11434")
    p.add_argument("--llama-server",help="Local llama-server URL (e.g. http://127.0.0.1:8080)")
    p.add_argument("--id",type=int)
    p.add_argument("--expires")
    args=p.parse_args()
    if args.mode=="demo":
        return demo()
    require(args.mode=="edit" or args.retain,"use --retain to work with your stored project")
    path=":memory:"
    if args.retain:
        folder=ROOT/".private"
        folder.mkdir(exist_ok=True)
        path=folder/"editor.sqlite"
    s=Store(path,args.project,args.branch)
    try:
        if args.mode=="edit":
            interact(s,args)
        elif args.mode=="note":
            require(len(args.topic)==1,"provide one --topic")
            body=input("Approved replacement note > ")
            if input("Type save to retain as a reusable preference > ")=="save":
                print("Note",s.add(args.topic[0],body,approved=True,expires=args.expires))
        elif args.mode=="list":
            print(pretty([dict(r) for r in s.active()]))
        elif args.mode=="revoke":
            s.revoke(args.id)
        elif args.mode=="forget":
            s.forget(args.session)
        elif args.mode=="export":
            print(s.accepted(args.session))
    finally:
        s.close()

if __name__=="__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nClosed.")
    except ValueError as e:
        sys.exit(str(e))
