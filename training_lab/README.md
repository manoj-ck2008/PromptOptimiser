# PromptOptimiser · getting started

The standalone [PromptOptimiser-Colab-Kaggle.ipynb](PromptOptimiser-Colab-Kaggle.ipynb) rebuilds its own synthetic corpus. Upload just the notebook to a fresh Python session and run all cells with `STAGE = "check"`. This needs no GPU. Select `preflight` for the real tokenizer, then `base` for GPU inference. The longer guide is [the master plan](PromptOptimiser-Master-Plan.md).

**Keep the project root on your laptop.** Never attach its historical ZIPs, the review database, previous pilot directories, or your entire working folder to Colab or Kaggle. The public experiment reads only its generated files. No model weights ship with this kit.

## 1 · Try the editor

In the supplied Windows project, run these from the project root.

```powershell
.\training_lab\Launch.ps1 demo
.\training_lab\Launch.ps1 edit --prior "Review the queue. Keep the identifiers unchanged. Use a table."
```

Type `use a checklist`, press Enter at the evidence preview, then type `accept`. Nothing executes. The offline rules recognize a few simple tasks and copy through many other requests. Use `edit` at the draft prompt for manual corrections. `/restart` starts over and `/quit` leaves. If script execution is restricted, use an existing Python 3.11+ interpreter directly in the folder.

```powershell
Set-Location training_lab
python local.py demo
python local.py edit --file "report.pdf=travels" --lock "no edits"
python -m unittest -v
python audit.py
```

`--prior` supplies a user turn. Use `--lock` for phrases which must survive verbatim. `--file` supplies an attachment name and one of `travels`, `recipient`, `local`, `missing` or `unknown`. The program never reads the referenced file. For a local language model, use the GPU dependencies in an isolated environment with compatible PyTorch and provide a trusted local Hugging Face model directory via `--model`. An optional `--adapter` points to a matching PEFT directory. No adapter is needed to try an untuned model. CPU float32 loading can be memory-intensive. Start with the small model.

The editor defaults to in-memory storage. The following examples opt in to plain local SQLite. Use only non-sensitive test prompts until you have decided on a storage policy.

```text
python local.py note --retain --project atlas --topic scope
python local.py list --retain --project atlas
python local.py edit --retain --project atlas --session example --topic scope
python local.py export --retain --project atlas --session example
python local.py forget --retain --project atlas --session example
```

Type `save` to approve a reusable replacement note. Supply `--branch` for a separate branch, `--search` for scoped keyword retrieval and `-scope` at the preview to exclude the topic. To withdraw a note, use `python local.py revoke --retain --project atlas --id N` with its numeric ID from `list`. This invalidates dependent sessions. `forget` deletes a named session. An accepted draft can only be printed while its source notes remain current. Retention and note approval never enable training.

## 2 · Review your historical data locally

The review commands expect `training_lab` beside the original six ZIP files and `research` directory. A kit downloaded without those files can still run the model lab, tests, editor and synthetic audits. Copy only the kit into that original folder to use the optional private review commands. The active workspace is already arranged this way.

```powershell
.\training_lab\Launch.ps1 audit
.\training_lab\Launch.ps1 review --count 10
.\training_lab\Launch.ps1 status
```

From inside `training_lab`, the equivalents are `python curate.py audit`, `python curate.py review --count 10` and `python curate.py status`. Use `--source` for a different snapshot root. `audit` writes ID membership for the five overlapping Gemini queues to `.private/crosswalk.csv`. `review` writes your decisions to `.private/review.sqlite`. Earlier judgments remain in the local event history. Enter `reset` to supersede an older confirmation. To revisit a record use `python curate.py review --id gem1-T02-01`. A confirmed interpretation does not approve a target or grant training permission.

## 3 · Reproduce the synthetic experiments

The included data is prebuilt. In a clean copy, these commands regenerate and validate it using only Python's standard library with SQLite FTS5.

```text
python schemas.py
python synthesize.py
python audit.py
python baseline.py
python -m unittest -v
```

The notebook automates the model setup. For a compatible single-GPU Linux machine with CUDA PyTorch already installed, use the equivalent commands below.

```text
python -m pip install -r requirements-gpu.txt
python experiment.py preflight --model small
python experiment.py base --profile smoke
```

On a single GPU, choose the synthetic training stage explicitly. Start with smoke, then inspect the paired results before scaling. Use one output location for each fixed configuration.

```text
python experiment.py train --profile smoke
python experiment.py train --profile pilot
python experiment.py compare --profile pilot --split challenge --limit 0
```

Training is pinned to the generated release manifest. Private inputs, provisional labels and external caches stay outside the synthetic run. The local 200-meaning review milestone tracks progress on a separate personal evaluation panel. It cannot authorize training on a private example. Review metrics and the guide before opting into `full`. Run `python experiment.py --help` for batch size, precision, seed, recovery and output controls.

## 4 · Optional external references

See [dataset terms and recommended uses](DATA_SOURCES.md) before selecting sources.

Use the notebook's `EXTERNAL` list or install `huggingface-hub==0.36.0` and a compatible `pyarrow>=18` then run `python external.py constraints recap ifeval bpo --limit 250`. Inspect the corresponding cards first. Files in `staging` are local research references only. Keep RECAP in place and share its source link only. Never copy the staging folder into a training split.

## 5 · Rebuild the handoff

`python package_lab.py book` embeds the current public modules in the notebook. `python package_lab.py replay` runs its default path in a temporary directory and compares the output reports to the bundled reports. `python package_lab.py pack` writes an allowlisted archive. Use a clean working copy for rebuilds. Regenerate the verification record after making any changes. The ZIP contains a SHA-256 index for all other members. Digest checks detect change relative to this bundle. They do not establish who created it.
