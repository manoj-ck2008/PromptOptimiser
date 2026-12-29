"""Single-GPU synthetic experiments. See the notebook for the intended run order."""
import argparse
from collections import Counter
import dataclasses
import gc
import importlib.metadata as md
import inspect
import math
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1")
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
os.environ["CUDA_VISIBLE_DEVICES"]="0"
from contract import (ROOT, SYSTEM, collate, encode, parse, prefix, pretty, read_split, require, sha, training_example)
from metrics import choose, paired, percentile, scores

MODELS={
    "small":("Qwen/Qwen3-1.7B","70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "large":("Qwen/Qwen3-4B-Instruct-2507","cdbee75f17c01a7cc42f958dc650907174af0554")}
# Train rows, validation loss rows, generation rows. Zero means the whole split.
PROFILES={"smoke":(32,16,16),"pilot":(2048,128,128),"full":(0,512,512)}
SYNTHETIC_MANIFEST = "973b596db3ef6aa6f23e51be4cffdc6938f8446ecc8d1e44af6885de1cfabd3a"
def save(path,obj):
    tmp=path.with_suffix(".part")
    tmp.write_bytes(pretty(obj).encode())
    tmp.replace(path)

def verify_data(root=ROOT/"data"):
    m=(root/"manifest.json").read_bytes()
    require(sha(m)==SYNTHETIC_MANIFEST,"unreviewed manifest: rebuild the supplied synthetic splits")
    a=parse((root/"audit.json").read_bytes())
    require(a["manifest_sha256"]==sha(m) and a["passed"] is True and a["max_shortcut"]<=0.60,
            "run synthesize.py and audit.py first")
    return sha(m)

def preflight(tokenizer,maximum):
    out={}
    for name in ("train","dev","test","challenge"):
        ns,ys=[],[]
        for r in read_split(name):
            ex=training_example(tokenizer,r,maximum)
            ns.append(len(ex["input_ids"]))
            ys.append(sum(t!=-100 for t in ex["labels"]))
        out[name]=dict(rows=len(ns),tokens=sum(ns),loss_tokens=sum(ys),max_tokens=max(ns),
            p95=percentile(ns,.95),max_new_tokens_needed=max(ys))
        require(max(ys)<=256, "raise generation budget for longest target")
    return out

def _save_pretrained_compat(model, target_dir: Path) -> None:
    try:
        params = inspect.signature(model.save_pretrained).parameters
    except (TypeError, ValueError):
        params = {}
    if "safe_serialization" in params:
        model.save_pretrained(target_dir, safe_serialization=True)
    else:
        model.save_pretrained(target_dir)


def _configure_greedy_generation(model) -> None:
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    if hasattr(gen_cfg, "do_sample"):
        gen_cfg.do_sample = False
    for attr in ("temperature", "top_p", "top_k", "min_p"):
        if hasattr(gen_cfg, attr):
            setattr(gen_cfg, attr, None)


def infer(model,tok,rows,target,batch_size=4):
    import torch
    model.eval()
    model.config.use_cache=True
    _configure_greedy_generation(model)
    results=[]
    tmp=target.with_suffix(".part")
    with torch.inference_mode(),tmp.open("w",encoding="utf-8",newline="\n") as f:
        for start in range(0,len(rows),batch_size):
            batch=rows[start:start+batch_size]
            seqs=[prefix(tok,r["x"]) for r in batch]
            width=max(map(len,seqs))
            ids=torch.tensor([[tok.pad_token_id]*(width-len(s))+s for s in seqs],device="cuda")
            mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in seqs],device="cuda")
            torch.cuda.synchronize()
            t0=time.perf_counter()
            tokens=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=256,do_sample=False,
                temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            ms=round(1000*(time.perf_counter()-t0),3)
            for r,seq,output in zip(batch,seqs,tokens[:,width:].tolist()):
                end=output.index(tok.eos_token_id) if tok.eos_token_id in output else len(output)
                raw=tok.decode(output[:end],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                item=dict(id=r["id"],raw=raw,ms=ms,concurrent_rows=len(batch),input_tokens=len(seq),output_tokens=end,
                          hit_cap=end==256)
                results.append(item)
                print(encode(item),file=f,flush=True)
    tmp.replace(target)
    return results

def _parse_version_tuple(version_str: str | None) -> tuple[int, int] | None:
    if not isinstance(version_str, str) or not version_str.strip():
        return None
    parts = version_str.strip().split(".")
    if len(parts) < 2:
        return None
    digits = []
    for part in parts[:2]:
        num = ""
        for ch in part:
            if ch.isdigit():
                num += ch
            else:
                break
        if not num:
            return None
        digits.append(int(num))
    return (digits[0], digits[1])


def _dtype_kwarg(from_pretrained_fn, dtype, transformers_version: str | None = None) -> dict:
    """Use dtype on Transformers >=4.56 / 5.x and torch_dtype on older or unversioned mocks."""
    try:
        params = inspect.signature(from_pretrained_fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "dtype" in params:
        return {"dtype": dtype}
    if "torch_dtype" in params and transformers_version is None:
        return {"torch_dtype": dtype}

    version_str = transformers_version
    if version_str is None:
        transformers_mod = sys.modules.get("transformers")
        version_str = getattr(transformers_mod, "__version__", None)
    ver = _parse_version_tuple(version_str)
    if ver is not None:
        return {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}
    return {"torch_dtype": dtype}


def _warmup_kwarg(training_args_cls, warmup_fraction: float = 0.04) -> dict:
    """Use warmup_ratio on Transformers 4.57 and float warmup_steps on Transformers 5.x."""
    if dataclasses.is_dataclass(training_args_cls):
        accepted = {f.name for f in dataclasses.fields(training_args_cls)}
        if "warmup_ratio" in accepted:
            return {"warmup_ratio": warmup_fraction}
        return {"warmup_steps": warmup_fraction}
    try:
        params = inspect.signature(training_args_cls).parameters
    except (TypeError, ValueError):
        params = {}
    if "warmup_ratio" in params:
        return {"warmup_ratio": warmup_fraction}
    if "warmup_steps" in params:
        return {"warmup_steps": warmup_fraction}
    transformers_mod = sys.modules.get("transformers")
    ver = _parse_version_tuple(getattr(transformers_mod, "__version__", None))
    if ver is not None and ver >= (5, 0):
        return {"warmup_steps": warmup_fraction}
    return {"warmup_ratio": warmup_fraction}


def load_eval_model(model_id: str, rev: str, dtype, quant, adapter_dir: Path | None = None):
    """Load base model (and optional saved PEFT adapter) in canonical inference state."""
    from transformers import AutoModelForCausalLM

    dtype_kw = _dtype_kwarg(AutoModelForCausalLM.from_pretrained, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=rev,
        quantization_config=quant,
        device_map={"": 0},
        trust_remote_code=False,
        token=False,
        use_safetensors=True,
        attn_implementation="sdpa",
        **dtype_kw,
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    model.config.use_cache = True
    _configure_greedy_generation(model)
    return model

def assert_reload_parity(in_memory_rows: list[dict], reloaded_rows: list[dict]) -> dict:
    """Verify aligned prediction rows match in length, id order, and raw output text."""
    if len(in_memory_rows) != len(reloaded_rows):
        raise ValueError(f"reload mismatch: length {len(in_memory_rows)} != {len(reloaded_rows)}")
    for idx, (expected, actual) in enumerate(zip(in_memory_rows, reloaded_rows)):
        if expected.get("id") != actual.get("id"):
            raise ValueError(
                f"reload mismatch: id mismatch at index {idx}: {expected.get('id')!r} != {actual.get('id')!r}"
            )
        if expected.get("raw") != actual.get("raw"):
            raise ValueError(f"reload mismatch: raw output differs for id={expected.get('id')!r}")
    return {"checked": len(in_memory_rows), "mismatches": 0, "passed": True}

def run():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["preflight","base","train","compare"])
    p.add_argument("--profile",choices=PROFILES,default="smoke")
    p.add_argument("--model",choices=MODELS,default="small")
    p.add_argument("--precision",choices=["nf4","bf16"],default="nf4")
    p.add_argument("--run-dir",type=Path,default=ROOT/"runs")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--batch",type=int,choices=[1,2,4,8],default=2)
    p.add_argument("--max-length",type=int,default=1536)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--split",choices=["dev","challenge","test"],default="dev")
    p.add_argument("--limit",type=int,default=None)
    args=p.parse_args()
    digest=verify_data()
    if args.stage=="train":
        require(args.split=="dev" and args.limit is None,"train only uses development diagnostics")
    require(not args.resume or args.stage=="train","resume only applies to training")
    if args.split=="test":
        require(args.stage=="compare" and args.profile=="full","test is for a frozen full-run adapter")
    require(args.limit is None or args.limit>=0,"negative limit")
    model_id,rev=MODELS[args.model]
    nt,nv,ng=PROFILES[args.profile]
    name=f"{args.model}-{args.precision}-{args.profile}-s{args.seed}-b{args.batch}"
    out=args.run_dir/name
    out.mkdir(exist_ok=True,parents=True)
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    # Load a pinned local snapshot so Transformers needs no extra unversioned metadata lookup.
    template=snapshot_download(model_id,revision=rev,token=False,
        allow_patterns=["*token*json","config.json","chat_template.jinja","vocab.json","merges.txt"])
    tok=AutoTokenizer.from_pretrained(template,local_files_only=True,trust_remote_code=False)
    require(tok.eos_token_id is not None and tok.pad_token_id is not None,"missing pad or EOS")
    if args.stage=="preflight":
        report=dict(model=model_id,revision=rev,manifest=digest,lengths=preflight(tok,args.max_length))
        save(out/"tokens.json",report)
        print(pretty(report))
        return
    import torch
    from transformers import set_seed
    set_seed(args.seed)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"select a single CUDA GPU runtime")
    require(tuple(map(int,torch.__version__.split(".")[:2]))>=(2,6),"choose CUDA PyTorch 2.6 or later")
    amp_bf16=torch.cuda.is_bf16_supported()
    require(args.precision!="bf16" or amp_bf16,"use nf4 on this GPU")
    from transformers import BitsAndBytesConfig
    dtype=torch.bfloat16 if amp_bf16 else torch.float16
    quant=None
    if args.precision=="nf4":
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=dtype)
    env={k:md.version(k) for k in ("torch","transformers","peft","accelerate","bitsandbytes","huggingface-hub","tokenizers")}
    config=dict(model=model_id,revision=rev,profile=args.profile,manifest=digest,system_sha256=sha(SYSTEM),
        code={f:sha((ROOT/f).read_bytes()) for f in ("contract.py","experiment.py","metrics.py")},
        seed=args.seed,precision=args.precision,amp=str(dtype),max_length=args.max_length,
        microbatch=args.batch,accumulation=16//args.batch,versions=env,cuda=torch.version.cuda,
        python=list(sys.version_info[:3]),gpu=torch.cuda.get_device_name(),decode="greedy/256")
    if (out/"run.json").exists():
        require(parse((out/"run.json").read_bytes())==config,"use another run directory for changed code, data or hardware")
    else:
        save(out/"run.json",config)
    adapter=out/"adapter"
    if args.stage=="compare":
        require((adapter/"adapter_model.safetensors").is_file(),"missing adapter")
    if args.stage=="train":
        require(not adapter.exists(),"completed run exists. Use compare or choose a fresh folder")
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint=get_last_checkpoint(str(out))
        require(bool(checkpoint)==args.resume,"checkpoint found, set resume. If none exists, disable resume")
        if checkpoint:
            require(all((Path(checkpoint)/f).exists() for f in ("optimizer.pt","trainer_state.json","adapter_model.safetensors","scheduler.pt")),
                    "latest checkpoint incomplete, restore the last complete checkpoint")
        train=[training_example(tok,r,args.max_length) for r in choose(read_split("train"),nt)]
        dev=[training_example(tok,r,args.max_length) for r in choose(read_split("dev"),nv)]
        print("Training rows",len(train),"supervised tokens",sum(sum(i!=-100 for i in x["labels"]) for x in train))
    rows=choose(read_split(args.split),args.limit if args.limit is not None else ng)
    for r in rows:
        training_example(tok,r,args.max_length)
    print(pretty(config))
    base_path=out/f"base-{args.split}-{len(rows)}.jsonl"
    def predict(label, eval_model=None):
        stem=f"{label}-{args.split}-{len(rows)}"
        path=out/(stem+".jsonl")
        if path.exists() and label=="base":
            result=[parse(line) for line in path.read_bytes().splitlines()]
        else:
            result=infer(eval_model,tok,rows,path,batch_size=args.batch)
        summary=scores(rows,result)
        summary["generation_cap_hits"]=sum(x["hit_cap"] for x in result)
        save(out/(stem+".json"),summary)
        save(out/"last-evaluation.json",dict(label=label,split=args.split,file=path.name))
        print(label,{k:summary[k] for k in ("n","invalid","macro_f1","checklist_proxy","all_four_actions","generation_cap_hits")})
        return result
    if args.stage=="base":
        base_model=None if base_path.exists() else load_eval_model(model_id,rev,dtype,quant)
        predict("base",base_model)
        return
    if args.stage=="train":
        model=load_eval_model(model_id,rev,dtype,quant)
        base=predict("base",model)
        from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
        from transformers import Trainer,TrainingArguments,TrainerCallback
        class Monitor(TrainerCallback):
            def on_log(self,args,state,control,logs=None,**kwargs):
                for k in ("loss","eval_loss"):
                    if logs and k in logs and not math.isfinite(logs[k]):
                        raise FloatingPointError("Nonfinite "+k)
        set_seed(args.seed)
        model.config.use_cache=False
        if quant:
            model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
        model=get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,
                                             lora_dropout=.05,bias="none",target_modules="all-linear"))
        model.print_trainable_parameters()
        step=min(100,max(1,math.ceil(len(train)/16)//4))
        warmup_kw=_warmup_kwarg(TrainingArguments,.04)
        tr=TrainingArguments(output_dir=str(out),per_device_train_batch_size=args.batch,
            per_device_eval_batch_size=args.batch,gradient_accumulation_steps=16//args.batch,
            num_train_epochs=1,learning_rate=1e-4,lr_scheduler_type="cosine",**warmup_kw,
            weight_decay=.01,optim="adamw_torch",max_grad_norm=1.,bf16=amp_bf16,fp16=not amp_bf16,
            gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
            eval_strategy="steps",eval_steps=step,save_strategy="steps",save_steps=step,save_total_limit=2,
            load_best_model_at_end=True,metric_for_best_model="eval_loss",greater_is_better=False,
            prediction_loss_only=True,logging_steps=min(10,step),logging_nan_inf_filter=False,
            dataloader_num_workers=0,report_to="none",push_to_hub=False,save_safetensors=True,
            remove_unused_columns=False,seed=args.seed,data_seed=args.seed)
        def batch(items):
            return {k:torch.tensor(v,dtype=torch.long) for k,v in collate(items,tok.pad_token_id).items()}
        trainer=Trainer(model=model,args=tr,train_dataset=train,eval_dataset=dev,data_collator=batch,callbacks=[Monitor()])
        result=trainer.train(resume_from_checkpoint=checkpoint)
        require(math.isfinite(result.training_loss) and result.global_step>0,"invalid fit")
        save(out/"fit.json",dict(metrics=result.metrics,steps=result.global_step,best=trainer.state.best_model_checkpoint,
                                 best_eval_loss=trainer.state.best_metric,
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                 history=trainer.state.log_history,
                                 reload_path="canonical_disk_reload"))
        _save_pretrained_compat(model, adapter)
        tok.save_pretrained(adapter)
        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model=load_eval_model(model_id,rev,dtype,quant,adapter_dir=adapter)
    else:
        if base_path.exists():
            base=predict("base")
        else:
            model=load_eval_model(model_id,rev,dtype,quant)
            base=predict("base",model)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        model=load_eval_model(model_id,rev,dtype,quant,adapter_dir=adapter)
    tuned=predict("adapter",model)
    delta=paired(rows,base,tuned)
    save(out/f"pair-{args.split}-{len(rows)}.json",delta)
    print(pretty(delta))

if __name__=="__main__":
    run()
