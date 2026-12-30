# PromptOptimiser

[![CI](https://github.com/manoj-ck2008/PromptOptimiser/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/manoj-ck2008/PromptOptimiser/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **I write terrible prompts at 2 a.m., then get annoyed when the LLM doesn't read my mind.**  
> So instead of learning to type like a normal human, I trained a local 1.7B specialist model whose sole job in life is to clean up my chaotic messages, resolve what I actually meant from context, protect my constraints, and hand me a self-contained prompt before the real model ever sees it.

It never executes your task. It never approves its own draft. It never invents files you forgot to attach. It just compiles messy human intent into clean JSON:

```json
{"action": "draft | ask | chat | mode_exit", "text": "..."}
```

> [!IMPORTANT]
> **Privacy & Dataset Boundary (Read First):** **Zero personal or private chat datasets are published in this repository, uploaded to Colab/Kaggle, or used to train any model here.** Every training and evaluation split is deterministically generated from scratch by [`synthesize.py`](training_lab/synthesize.py) and [`corpus_v3.py`](training_lab/corpus_v3.py). The local workbench binds strictly to `127.0.0.1`, scrubs API keys/emails/phone numbers before inference, and keeps optional SQLite memory strictly local under `.private/`.

---

## Why Build a Specialist Instead of Prompting a Giant Frontier Model?

Because paying frontier latency and tokens just to fix `"unchanged except under src/ui"` or `"yes, B. don't touch the API"` is silly, and general chat models love to be *helpful* in all the wrong ways (turning `"a diagram is optional"` into `"Include a diagram"`, silently executing the task instead of rewriting it, or leaking credentials).

PromptOptimiser splits the problem cleanly:
- **Deterministic Python handles the boring, high-stakes stuff:** secret scrubbing, SQLite FTS5 approved project notes, versioned revocation, stale-draft rejection, and strict JSON/GBNF validation.
- **A fine-tuned `Qwen3-1.7B` specialist (`~1.1 GB` at `Q4_K_M`) handles the messy language stuff:** resolving pronouns, applying a late correction to only its field, respecting optionality, ignoring prompt injections hidden in `file` text, handling Telugu-English code-mixing, and knowing when to shut up and ask one sharp clarifying question.

```mermaid
flowchart LR
    U["Messy user input + context"] --> S["Deterministic Shell\n(Scrub secrets + SQLite FTS5 notes)"]
    S --> M["Qwen3-1.7B Specialist\n(Ollama / llama-server + GBNF)"]
    M --> D{"action?"}
    D -->|draft| V["Constraint & Lock Audit\n+ Word-level Diff"]
    D -->|ask| Q["One focused question"]
    D -->|chat / mode_exit| C["Brief reply / stop editing"]
    V --> A{"You click Accept?"}
    A -->|Yes| Out["SHA-256 Receipt + Copy\n(Nothing executed)"]
    A -->|Revise| U
```

---

## Interactive Examples (Real Outputs From Our Trained 1.7B Specialist)

Click any scenario below to inspect the exact unedited outputs from our trained `1.7b-bf16-rslora-v3-e2-s42` run on the held-out out-of-distribution `CHALLENGE-24` probe suite (zero cherry-picking; even the misses are linked below).

<details>
<summary><strong>1. Scope reversal trap: "unchanged except under `src/ui`"</strong></summary>

- **Prior user turn:** `Please standardize naming across the whole tree.`
- **Messy follow-up:** `unchanged except under \`src/ui\``
- **Old NF4 pilot (broken):** `Standardize naming across the whole tree. Do not change anything else.` *(reversed the constraint!)*
- **Trained 1.7B specialist:**
  ```json
  {"action":"draft","text":"Standardize naming only under `src/ui`. Leave the rest of the tree unchanged."}
  ```
</details>

<details>
<summary><strong>2. Preserving optionality: "a diagram is fine too"</strong></summary>

- **Prior user turn:** `Compare the streaming and batch approaches in a table.`
- **Messy follow-up:** `a diagram is fine too`
- **Old NF4 pilot (broken):** `Compare the streaming and batch approaches. Use a diagram.` *(turned an optional nice-to-have into a mandate!)*
- **Trained 1.7B specialist:**
  ```json
  {"action":"draft","text":"Cover both the streaming and batch approaches in a table. A diagram is optional."}
  ```
</details>

<details>
<summary><strong>3. Unavailable local screenshot: stopping hallucinated access</strong></summary>

- **Attachment state:** `chart.png` (`state: "local"`, recipient cannot see it)
- **Messy prompt:** `copy the red rows from the screenshot into a table`
- **Old NF4 pilot (broken):** `Copy the red rows from chart.png into a table.` *(told the recipient to read a file they do not have!)*
- **Trained 1.7B specialist:**
  ```json
  {"action":"ask","text":"Can you include chart.png for the recipient?"}
  ```
</details>

<details>
<summary><strong>4. Option resolution + rejecting an assistant's unsolicited idea</strong></summary>

- **Prior turns:**
  - `user`: `Choose a way to split the report.`
  - `assistant`: `A. by customer. B. by region. Also change the API.`
- **Messy follow-up:** `yes, B. don't touch the API`
- **Old NF4 pilot (broken):** `Choose a way to split the report. Use B. Do not touch the API.` *(left "B" unresolved for a recipient with no history!)*
- **Trained 1.7B specialist:**
  ```json
  {"action":"draft","text":"Split the report by region. Do not touch the API."}
  ```
</details>

<details>
<summary><strong>5. Telugu-English code-mixing: selecting only the second topic</strong></summary>

- **Prior user turn:** `First explain the queue, then the stack, both in C.`
- **Messy follow-up:** `తర్వాతది మాత్రమే, no changes to the existing code`
- **Old NF4 pilot (broken):** `Explain the queue, then the stack. Use C. Leave the existing code unchanged.` *(explained both!)*
- **Trained 1.7B specialist (character-for-character gold match):**
  ```json
  {"action":"draft","text":"Explain only the stack in C. Leave the existing code unchanged."}
  ```
</details>

<details>
<summary><strong>6. Honesty corner: where v1 still trips (8/24 misses on CHALLENGE-24)</strong></summary>

No benchmark theater here. Out of 24 hand-crafted out-of-distribution probes, v1 passed **20/24 actions (83.3%)** and **16/24 strict semantic checks (66.7%)**. The remaining 8 failures are documented line-by-line in [evaluation/RUN1_EVAL_REPORT.md](evaluation/RUN1_EVAL_REPORT.md):
- 25-sentence rambling wall-of-text inputs (training rows are short 2 to 5 sentence turns)
- Cross-unit numeric edits (`4 minute` -> `90 seconds`) keeping both values
- Conversational opt-outs (`"dont optimise this. i want an actual review from you"`) missing `mode_exit`
- Minor synthetic boilerplate bleed on ambiguous attachments (`may.csv` vs `june.csv`)

All 8 are clear data-diversity items for a future v2, intentionally deferred so v1 ships and gets real-world usage first.
</details>

---

## Verified Benchmark Results (`1.7b-bf16-rslora-v3-e2-s42`)

Trained on a single Colab Pro NVIDIA L4 (`22 GiB` VRAM, native `bf16` rsLoRA `r=32`, Liger-Kernel fused ops, `10.59 GiB` peak VRAM, `4.21 hrs`, `~11.6` compute units). Full artifact bundle verified in [training_lab/output_model_posttraining/1.7b-bf16-rslora-v3-e2-s42-summary.zip](training_lab/output_model_posttraining/1.7b-bf16-rslora-v3-e2-s42-summary.zip) and [evaluation/RUN1_EVAL_REPORT.md](evaluation/RUN1_EVAL_REPORT.md).

| Metric | Old NF4 Pilot (`2k` v2.1) | **Current v1 (`1.7B bf16 rsLoRA`, `41k` v3)** | Gain |
|---|---:|---:|---:|
| Reload parity (in-memory vs disk) | `13/16` diffs (smoke) | **`0/8` diffs (`100%` strict match)** | Fixed |
| `DEV-128` action accuracy (same rows) | `79.7%` | **`100.0%` (`128/128`)** | `+20.3 pts` |
| `DEV-128` matched contrast quads (all 4 right) | `7.7%` (`1/13`) | **`100.0%` (`13/13`)** | `+92.3 pts` |
| `DEV-512` full dev eval (`54` contrast quads) | not run | **`100.0%` (`512/512` exact JSON, `54/54` quads)** | `0` misses |
| `CHALLENGE-24` action accuracy (OOD) | `70.8%` (`17/24`) | **`83.3%` (`20/24`)** | `+12.5 pts` |
| `CHALLENGE-24` semantic pass (OOD) | `41.7%` (`10/24`) | **`66.7%` (`16/24`)** | `+25.0 pts` |
| `CHALLENGE-24` `ask` recall (OOD) | `20.0%` (`1/5`) | **`60.0%` (`3/5`)** | `3.0x` |
| Sealed `test` split | untouched | untouched (`allow_sealed_test=False`) | Sealed |

---

## Quickstart: Use It Right Now

### 1. Launch the Local Workbench (Zero Dependencies, Works Immediately)
No pip install required. Pure Python standard library + SQLite FTS5, bound strictly to `127.0.0.1`:

```powershell
# Windows PowerShell
.\training_lab\Launch.ps1 ui
```

```bash
# macOS / Linux
python3 training_lab/web_ui.py
```

Open `http://127.0.0.1:8765/`. If Ollama isn't running yet, the workbench automatically falls back to the offline deterministic rules backend so you can test presets, secret scrubbing, approved notes, diffs, and SHA-256 acceptance receipts immediately.

Prefer the terminal?
```bash
python3 training_lab/local.py demo
python3 training_lab/local.py edit --ollama prompt-optimiser --prior "Review the queue. Use a table."
python3 training_lab/local.py edit --llama-server http://127.0.0.1:8080
```

### 2. Export Your Trained Drive Weights to GGUF (Free Colab CPU, ~5 Minutes)
Model weights are too large for Git (and intentionally not committed here). If your merged `bf16` weights are in Google Drive from `PromptOptimiser-OneClick-Train.ipynb`:

1. Upload [`training_lab/PromptOptimiser-Export-GGUF.ipynb`](training_lab/PromptOptimiser-Export-GGUF.ipynb) to Google Colab on a free **CPU runtime** (zero GPU compute units).
2. Click **Runtime -> Run all**. It builds `llama.cpp`, converts `merged_hf` to **`Q4_K_M` (~1.1 GB)** and **`Q8_0` (~1.8 GB)**, runs a 5-probe live GBNF smoke test, and syncs the verified bundle + `SHA256SUMS` back to Google Drive.
3. Download the export folder and register it in [Ollama](https://ollama.com/download) with one command:

```powershell
# Windows PowerShell
.\scripts\setup_ollama.ps1 -BundleDir "$HOME\Downloads\1.7b-bf16-rslora-v3-e2-s42"
```

```bash
# macOS / Linux
bash scripts/setup_ollama.sh ~/Downloads/1.7b-bf16-rslora-v3-e2-s42
```

> **Note for Qwen3 in Ollama:** Always invoke Qwen3 with `--think=false` (or `"think": false` in the Ollama API) so it outputs pure JSON instead of thinking tokens. Both `setup_ollama.*` and `runtime_client.py` do this automatically.

### 3. Want to Train Your Own Copy?
Upload [`training_lab/PromptOptimiser-OneClick-Train.ipynb`](training_lab/PromptOptimiser-OneClick-Train.ipynb) to Google Colab (L4, A100, or G4 GPU) and click **Runtime -> Run all**. It handles Drive mount, Transformers 5.x compatibility, corpus v3 build, live throughput calibration, resumable NVMe-to-Drive checkpoint sync, reload parity verification, and `merged_hf` export automatically.

---

## Repository Map

| Path | What It Does |
|---|---|
| [`training_lab/web_ui.py`](training_lab/web_ui.py) | Localhost-only (`127.0.0.1`) zero-dependency PromptOptimiser Workbench UI |
| [`training_lab/runtime_client.py`](training_lab/runtime_client.py) | Ollama (`think=False` + JSON schema), `llama-server` (GBNF), and offline Rules clients + `PromptWorkbench` |
| [`training_lab/local.py`](training_lab/local.py) | Keyboard-driven CLI editor (`demo`, `edit`, `note`, `revoke`, `export`) |
| [`training_lab/contract.py`](training_lab/contract.py) | Single source of truth for wire format, secret scrubbing, and prompt serialization |
| [`training_lab/store.py`](training_lab/store.py) | Scoped SQLite FTS5 approved-notes store with revocation and stale-acceptance guards |
| [`training_lab/verifier.py`](training_lab/verifier.py) | Two-layer deterministic semantic verifier + 6,519-row adversarial corruption gate |
| [`training_lab/synthesize.py`](training_lab/synthesize.py) & [`corpus_v3.py`](training_lab/corpus_v3.py) | Deterministic synthetic v2.1 + context-sensitive v3 corpus generators (`0` eval overlap) |
| [`training_lab/train_specialist.py`](training_lab/train_specialist.py) | Resumable L4/A100/G4/T4 training engine with reload parity and atomic Drive sync |
| [`training_lab/export_runtime.py`](training_lab/export_runtime.py) | GBNF grammar, Ollama `Modelfile`, `llama.cpp` GGUF wrapper, and quant parity gate |
| [`training_lab/PromptOptimiser-OneClick-Train.ipynb`](training_lab/PromptOptimiser-OneClick-Train.ipynb) | Single-click Colab/Kaggle training notebook |
| [`training_lab/PromptOptimiser-Export-GGUF.ipynb`](training_lab/PromptOptimiser-Export-GGUF.ipynb) | Free-CPU Colab GGUF (`Q4_K_M` + `Q8_0`) converter + live GBNF smoke tester |
| [`scripts/setup_ollama.ps1`](scripts/setup_ollama.ps1) & [`setup_ollama.sh`](scripts/setup_ollama.sh) | SHA-256 verification + one-command Ollama model registration |
| [`scripts/verify_public_tree.py`](scripts/verify_public_tree.py) | Automated privacy, secret, and file-size guard for public commits |
| [`evaluation/RUN1_EVAL_REPORT.md`](evaluation/RUN1_EVAL_REPORT.md) | Full Run 1 empirical evaluation report vs. NF4 pilot baseline |

---

## Verification & Tests

Run the full offline test suite (no GPU, network, or private data required):

```bash
python3 -m unittest discover -s training_lab -p "test_*.py" -v
python3 training_lab/verifier.py --corruption-gate
python3 scripts/verify_public_tree.py
```

## License

Apache License 2.0. See [LICENSE](LICENSE). Base model weights (`Qwen/Qwen3-1.7B`) are subject to Qwen's Apache 2.0 license.
