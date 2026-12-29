"""Build the standalone notebook and a deterministic allowlisted source bundle."""
from pathlib import Path
import argparse
import json
import sys
import tempfile
import zipfile
from contract import ROOT, pretty, sha, parse

PUBLIC = ["contract.py","probes.py","synthesize.py","schemas.py","audit.py","store.py","local.py",
          "metrics.py","baseline.py","diagnose.py","experiment.py","external.py","requirements-gpu.txt"]
BOOK = "PromptOptimiser-Colab-Kaggle.ipynb"
PLAN = "PromptOptimiser-Master-Plan.md"
ARCHIVE = "PromptOptimiser-Kit.zip"
ALLOW = PUBLIC + [BOOK,PLAN,"curate.py","panel.py","test_lab.py","package_lab.py","record.schema.json","source-pins.json",
                   "README.md","DATA_SOURCES.md","Launch.ps1",".gitignore","verification.json"] + [
               "data/"+name for name in ["train.jsonl","dev.jsonl","test.jsonl","challenge.jsonl","manifest.json","audit.json","baseline.json","diversity.json"]]

def notebook():
    cells=[]
    def cell(s,code=False,hidden=False):
        c=dict(cell_type="code" if code else "markdown",metadata={},id=f"po-{len(cells):02d}",source=s.strip().splitlines(keepends=True))
        if code:
            c.update(execution_count=None,outputs=[])
            compile(s.strip(),c["id"],"exec")
            if hidden:
                c["metadata"]={"jupyter":{"source_hidden":True},"cellView":"form"}
        cells.append(c)
    def code(s):
        cell(s,True)
    cell("""# PromptOptimiser · model lab

**Start here.** Run all cells in a fresh Colab or Kaggle Python notebook. The default check uses no GPU, network, account token, Drive mount or external file. Every example is generated from the code below.

Choose a stage in the next cell and rerun all cells. Model stages need internet to fetch the pinned public model and packages. Use one NVIDIA GPU for generation and training. Never upload conversation archives, reviewer files or a private database.

| Stage | What it does |
|---|---|
| `check` | Rebuild the splits, verify hashes and shortcuts, score two offline baselines |
| `preflight` | Check all examples against the real tokenizer without loading model weights |
| `base` | Measure the untuned model on the selected synthetic panel |
| `train` | Run tokenizer checks, record the base, train a new adapter, and compare the same inputs |
| `compare` | Reload a completed adapter for another evaluation |

**Training decision.** Selecting `train` explicitly runs a synthetic experiment only. This notebook checks the release manifest and each loaded split. It has no private training path. Acceptance of wording and permission to reuse data are separate.""")
    code('''STAGE = "check"       # check, preflight, base, train, compare
PROFILE = "smoke"     # smoke = 32, pilot = 2048, full = all train rows
MODEL = "small"       # small = Qwen3 1.7B, large = Qwen3 4B Instruct 2507
PRECISION = "nf4"     # nf4 for T4, bf16 for an unquantized base on a compatible GPU
MICROBATCH = 2         # reduce to 1 if VRAM is tight. Use a new run folder after changes.
SEED = 42
RESUME = False          # only your trusted checkpoint from the same environment
EVAL_SPLIT = "dev"     # challenge after pilot, test once for a frozen full adapter
EVAL_LIMIT = None       # use profile size. Set 0 for the whole split in compare.
EXTERNAL = []           # optional names "constraints", "ifeval", "bpo", "recap"
SAVE_CHECKPOINTS = True
RUNS_FOLDER = None      # optional absolute persistence folder that you control''')
    cell("""## 1 · Prepare the workspace

The reproducible source cells are folded for readability. Each writes one plain-text module. Expand them to inspect the generator, prompt, validation logic or training loop. Runtime files live under a dedicated versioned directory. Only run your own trusted copies.""")
    pin=sha((ROOT/"data/manifest.json").read_bytes())
    code('''from pathlib import Path
import hashlib, json, os, subprocess, sys, zipfile
EXPECTED_MANIFEST = "'''+pin+'''"
HOME = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
LAB = HOME / ("prompt_optimiser_" + EXPECTED_MANIFEST[:10])
LAB.mkdir(parents=True, exist_ok=True)
RUNS = Path(RUNS_FOLDER).expanduser().resolve() if RUNS_FOLDER else LAB / "runs"
def write_module(name, text, digest):
    content = text.encode("utf-8")
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Embedded source change in " + name)
    (LAB / name).write_bytes(content)
def execute(*args):
    subprocess.run([sys.executable, *map(str,args)], cwd=LAB, check=True,
                   env={**os.environ, "PYTHONUTF8":"1", "HF_HUB_DISABLE_TELEMETRY":"1"})
if STAGE not in ("check","preflight","base","train","compare"):
    raise ValueError("Unknown stage")
print(LAB)''')
    for filename in PUBLIC:
        src=(ROOT/filename).read_text(encoding="utf-8")
        if not src.endswith("\n"):
            src+="\n"
        if "'''" in src:
            raise ValueError("source string delimiter")
        cell("#@title "+filename+"\nwrite_module("+repr(filename)+", r'''"+src+"''', "+repr(sha(src))+")",True,True)
    cell("""## 2 · Rebuild and audit

This step rejects input overlap, mismatched targets, malformed records and a shortcut score above 60% on the balanced draft-or-ask panel. A 50% shortcut score measures only these probes. The rule baseline has no language model. The challenge set contains original, out-of-template examples.""")
    code('''execute("schemas.py")
execute("synthesize.py")
data = LAB / "data"
digest = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
if digest != EXPECTED_MANIFEST:
    raise RuntimeError("Split hashes changed. Compare Python version and the generator before any training.")
execute("audit.py")
execute("diagnose.py")
execute("baseline.py")
execute("local.py","demo")
print("Rebuilt and verified", digest)''')
    cell("""## 3 · Optional dependencies and external research

Keep `EXTERNAL` empty to skip. Staging is separate from the four generated splits. Review the [SmolTalk component terms](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), [RECAP conditions](https://huggingface.co/datasets/megagonlabs/recap), [BPO provenance](https://huggingface.co/datasets/zai-org/BPO) and [IFEval task](https://huggingface.co/datasets/google/IFEval) before selecting sources. No external record is exported or trained on. Optional staging failure leaves the synthetic workflow available.

Use a fresh Python runtime. The install keeps the runtime's own CUDA Torch build. All model code runs in a fresh subprocess. The notebook never logs in or uploads an adapter.""")
    code('''if STAGE != "check":
    execute("-m","pip","install","-q","-r","requirements-gpu.txt")
if EXTERNAL:
    needed = ["huggingface-hub==0.36.0"] + (["pyarrow>=18"] if "constraints" in EXTERNAL else [])
    execute("-m","pip","install","-q",*needed)
    for source in EXTERNAL:
        try:
            execute("external.py",source,"--limit","250")
        except subprocess.CalledProcessError:
            print("Optional reference staging failed for",source,". Check the source before using it.")''')
    cell("""## 4 · Run one experiment

Start with `preflight`, then `base` using the smoke profile. Inspect JSON and token lengths. Try `train` on smoke, then pilot. A smoke run tests two updates. It cannot establish quality. Use a separate profile for scaling. Stop if numbers, identifiers or explicit limits change.

**Recovery.** Use a persistent run folder or restore the trusted results archive with its `runs` directory under the displayed workspace. Keep settings and GPU identical. Enable `RESUME` only if a complete checkpoint exists. A finished adapter needs `compare`. If a notebook runtime disappears, unexported ephemeral files can disappear too.""")
    code('''common = ["--model",MODEL,"--precision",PRECISION,"--profile",PROFILE,"--batch",MICROBATCH,
          "--seed",SEED,"--run-dir",RUNS]
if STAGE in ("preflight","train"):
    execute("experiment.py","preflight",*common)
if STAGE in ("base","train","compare"):
    cmd = ["experiment.py",STAGE,*common,"--split",EVAL_SPLIT]
    if RESUME and STAGE == "train":
        cmd.append("--resume")
    if EVAL_LIMIT is not None:
        cmd.extend(["--limit",EVAL_LIMIT])
    execute(*cmd)
RUN = RUNS / f"{MODEL}-{PRECISION}-{PROFILE}-s{SEED}-b{MICROBATCH}"
print("Completed",STAGE)''')
    cell("""## 5 · Inspect exact outputs

A checklist pass checks expected wording fragments mechanically. It cannot certify faithfulness. Latency is wall time for a generation batch. Inspect the original input, the base and the adapter side by side. For a real device decision, time one request at a time.""")
    code('''if STAGE in ("base","train","compare"):
    records = {r["id"]:r for r in (json.loads(s) for s in (data / (EVAL_SPLIT+".jsonl")).read_text(encoding="utf-8").splitlines())}
    label = "base" if STAGE == "base" else "adapter"
    last = json.loads((RUN / "last-evaluation.json").read_text(encoding="utf-8"))
    assert last["label"] == label and last["split"] == EVAL_SPLIT
    latest = RUN / last["file"]
    paired_base = latest.with_name(latest.name.replace("adapter-","base-",1))
    base_by_id = {o["id"]:o["raw"] for o in map(json.loads,paired_base.read_text(encoding="utf-8").splitlines())}
    for line in latest.read_text(encoding="utf-8").splitlines()[:5]:
        result=json.loads(line)
        r=records[result["id"]]
        print(json.dumps(r["x"],ensure_ascii=False,indent=2))
        print("Reference",r["y"])
        print("Base",base_by_id[r["id"]])
        if label == "adapter":
            print("Adapter",result["raw"])
        print()
else:
    print("No model generations requested.")''')
    cell("""## 6 · Save your results

Download the generated ZIP from the file panel before leaving the runtime. It contains summary reports and, for model stages, run artifacts. It excludes third-party staging files and base model weights. Keeping checkpoints makes the archive larger and enables resuming trusted runs.""")
    code('''result_zip = HOME / f"PromptOptimiser-{RUN.name}-{STAGE}-{EVAL_SPLIT}.zip"
with zipfile.ZipFile(result_zip,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as output:
    for filename in ("manifest.json","audit.json","baseline.json","diversity.json"):
        output.write(data / filename, "reports/"+filename)
    if STAGE != "check" and RUN.is_dir():
        for path in sorted(RUN.rglob("*")):
            rel=path.relative_to(RUN)
            if path.is_symlink() or not path.is_file() or path.suffix == ".part":
                continue
            if len(rel.parts)>1 and rel.parts[0]!="adapter" and not (SAVE_CHECKPOINTS and rel.parts[0].startswith("checkpoint-")):
                continue
            if len(rel.parts)==1 and path.suffix not in (".json",".jsonl"):
                continue
            output.write(path,"runs/"+RUN.name+"/"+rel.as_posix())
print("Save this archive",result_zip,round(result_zip.stat().st_size/1e6,2),"MB")''')
    result=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                       "language_info":{"name":"python","version":"3.12"}},cells=cells)
    (ROOT/BOOK).write_bytes(pretty(result).encode())

def check_notebook():
    book=parse((ROOT/BOOK).read_bytes())
    with tempfile.TemporaryDirectory() as temp:
        import os
        original=Path.cwd()
        try:
            os.chdir(temp)
            ns={}
            for index,c in enumerate(book["cells"]):
                if c["cell_type"]=="code":
                    exec(compile("".join(c["source"]),f"cell-{index}","exec"),ns)
            with zipfile.ZipFile(ns["result_zip"]) as z:
                if set(z.namelist())!={"reports/"+n for n in ["manifest.json","audit.json","baseline.json","diversity.json"]}:
                    raise ValueError("unexpected output")
                for name in z.namelist():
                    if z.read(name)!=(ROOT/"data"/Path(name).name).read_bytes():
                        raise ValueError("drift in "+name)
            print("Isolated default notebook replay passed. Outputs matched.")
        finally:
            os.chdir(original)

def pack():
    files={name:(ROOT/name).read_bytes() for name in ALLOW}
    files["SHA256SUMS"]="".join(f"{sha(b)}  {p}\n" for p,b in sorted(files.items())).encode()
    with zipfile.ZipFile(ROOT/ARCHIVE,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,b in sorted(files.items()):
            info=zipfile.ZipInfo("training_lab/"+name,date_time=(2026,12,28,0,0,0))
            z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(ROOT/ARCHIVE) as z:
        if z.testzip() or any(z.read("training_lab/"+k)!=v for k,v in files.items()):
            raise ValueError("ZIP readback mismatch")
    print(ARCHIVE,len(files),"members",sha((ROOT/ARCHIVE).read_bytes()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["book","replay","pack"])
    opt=p.parse_args()
    {"book":notebook,"replay":check_notebook,"pack":pack}[opt.action]()
