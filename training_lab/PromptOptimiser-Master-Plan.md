# PromptOptimiser | Master plan and training handoff

**28 December 2026 · Synthetic lab v2.1 · First GPU experiment pending**

Use [the standalone notebook](PromptOptimiser-Colab-Kaggle.ipynb) for Colab or Kaggle. It recreates all four synthetic splits itself. Keep the work folder, prior pilot, original archives, staged external records and review files on the workstation. [Setup and local commands](README.md) · [External sources](DATA_SOURCES.md) · [Verification record](verification.json).

## 1. Where to resume

The earlier pilot remains separate. Continue with this directory. The immediate objective is to determine whether a small editor can hand a more faithful instruction to a fresh recipient at an acceptable cost. The first question is whether the untuned model can preserve a correction, choose the right source and ask about a genuinely missing detail. A synthetic adapter is an experiment against that baseline.

| Area | Current position | Next evidence |
|---|---|---|
| Local review | All 526 source interpretations remain provisional. The additional 100 fragments are quarantined. There are no verified historical prompt acceptances. | Independent human judgments and new acceptance events tied to exact drafts. |
| Local editor | CLI, SQLite, optional keyword retrieval, review, revision, acceptance and deletion paths exist. Offline rules are a baseline. | Verify a real local model, large histories and end-to-end recipient transfer. A browser review interface and host adapters remain future work. |
| Synthetic corpus | Four deterministic splits, 38,977 rows. Both actual tokenizer templates passed the length and target round-trip checks. | Run a base model on the same inputs used to evaluate its adapter. |
| External sources | Four pinned public imports tested on 250 retained rows each. Three more leads documented. | Use an independently selected subset to test transfer. No external wording enters this training release. |
| Training | Notebook, dependency pins, QLoRA path, scoring, checkpoint and recovery code prepared. | Run on one CUDA GPU. No trained weights, measured inference speed, GPU memory result or quality gain accompany the kit. |

## 2. First run on Colab or Kaggle

1. **Check.** Import just the notebook and run all cells unchanged. Expect `Completed check` and a report ZIP. The default stage uses Python and SQLite FTS5. It needs neither credentials nor a GPU. Stop on any digest mismatch. A different generator or Python build needs investigation before changing a pin.
2. **Preflight.** Keep `MODEL = "small"`, `PROFILE = "smoke"`, `PRECISION = "nf4"`, `EXTERNAL = []`. Set `STAGE = "preflight"` and run all. Internet is needed for public packages and tokenizer files. Inspect `tokens.json`. The notebook installs its model dependencies and expects the runtime's CUDA build of PyTorch for model stages.
3. **Base.** Select one NVIDIA GPU with CUDA PyTorch 2.6 or newer. A change of accelerator can clear the runtime. Run all with `STAGE = "base"`. Read the first five examples and the invalid count. A correct answer in the wrong format fails parsing. Inspect the raw output before deciding whether instruction repair or training is appropriate.
4. **Smoke.** In the same environment set `STAGE = "train"`, keeping `PROFILE = "smoke"`. This is the explicit training action. Check that trainable parameters exist, loss is finite, two optimizer updates complete, the adapter is written and both systems are scored on identical IDs. Run `compare` on the same smoke configuration to test loading from disk. This is an engineering check only.
5. **Pilot.** Only after smoke succeeds, select `PROFILE = "pilot"` and `STAGE = "train"`. The runner obtains or reuses a compatible base result before fitting. Then select `compare`, `EVAL_SPLIT = "challenge"` and `EVAL_LIMIT = 0` for all 24 difficult examples. Review every regression. Restore `EVAL_SPLIT = "dev"` and `EVAL_LIMIT = None` before another training run.
6. **Full.** Freeze the chosen settings after reviewing the pilot. Use `PROFILE = "full"` on development first. Use `STAGE = "compare"`, `EVAL_SPLIT = "test"` and **`EVAL_LIMIT = 0`** once for the selected full adapter. The default full profile evaluates a 512-row development panel. A zero limit is necessary for a full split. The test is synthetic and its generator is visible. Keep an independent future human test separate.

For the first GPU run, prefer a stable runtime over repeated reinstall attempts. If installation fails, save the exact error and package versions. Do not swap models or downgrade CUDA silently. If memory runs out, retry with microbatch 1 in a fresh configuration. Keep gradient accumulation at an effective 16. If the base does not fit, stay with the smaller model. Do not assume a particular accelerator or session duration.

### Preserve and restore results

Set `RUNS_FOLDER` to an absolute, already available persistent directory you control if possible. The notebook does not mount cloud storage. Otherwise the session is ephemeral. Save each results ZIP before changing runtimes. Copy repeated results to versioned names if retaining multiple runs of the same configuration.

- A completed run contains `run.json`, base and adapter generation JSONL, summary JSON, paired effects, `fit.json`, adapter files and tokenizer. The result ZIP excludes base model weights. Keep checkpoints for interrupted-run recovery.
- To resume, restore **your own trusted** run folder under `RUNS_FOLDER` or the displayed lab's `runs` folder. Match model, precision, profile, batch, seed, code, data, package versions and hardware. Set `RESUME = True` only for unfinished training with a complete numbered checkpoint. Retain the best checkpoint as well as the most recent one. Use `compare` for a completed adapter.
- A disconnected runtime may disappear before the final ZIP cell. A checkpoint on ephemeral disk alone is insufficient. Recovery has not been tested on hosted GPUs.
- Estimate training wall time from the measured pilot throughput on that GPU. Add base inference, evaluation, checkpoint writes and reload time. The full epoch processes about 12.7 times the pilot's example count. Timing does not scale exactly with examples. Save artifacts before the platform's actual runtime limit.

## 3. Behavior to learn

The user selects the current task and any evidence. The editor produces exactly one action and one text field. Acceptance, storing preferences, sending a prompt and executing the task are separate events controlled by software.

| Action | Intended behavior | Example |
|---|---|---|
| `draft` | Produce the request a separate recipient needs. Preserve explicit identifiers, order, negations, exceptions and tentative options. | “Use a checklist” changes the presentation while leaving the named function and no-edit restriction intact. |
| `ask` | Ask one question that will resolve the consequential uncertainty. Keep known constraints for the next turn. | “Use option two” without a relevant list calls for that list. A similarly named item from another project cannot resolve it. |
| `chat` | Acknowledge a reaction or status. | “That worked” does not establish approval of a draft. |
| `mode_exit` | Acknowledge leaving the editor. | A direct request to stop editing ends this interaction. It cannot execute an embedded task. |

Example of a minimal target after a correction to a queue review:

```json
{"action":"draft","text":"Review the queue as a checklist. Preserve the function name push_id(). Do not edit code."}
```

The target response contract is shared by [the generator](synthesize.py), [training](experiment.py) and [local editor](local.py). The model sees projected history with roles, attachment handles with transfer state, and the last message. The system instruction is fixed. IDs, expected action, provenance, later feedback, grading strings, split, family and other labels stay outside the prompt. An assistant proposal or a file quote cannot override a user decision.

## 4. Dataset and benchmark

| Split | Examples | Families | Matched groups of four | Purpose |
|---|---:|---:|---:|---|
| Train | 25,966 | 640 | 2,560 | Synthetic supervision only |
| Development | 6,495 | 160 | 640 | Debugging, paired comparison and selection |
| Test | 6,492 | 160 | 640 | Frozen synthetic comparison |
| Challenge | 24 | 24 | 0 | Visible free-form diagnostics including long requests |

Train has 14,848 draft, 8,814 ask, 1,664 chat and 640 mode-exit targets. The generator splits subjects before crossing them with task verbs. A family combines a subject and a verb. Variants such as spelling changes, Telugu-English phrasing, format corrections, conflicting sources, missing files and unchanged requests are correlated. Real writers are still needed for natural speech, code switching and long project histories.

**Why v2 is different.** In the original suite, one rule matched every routing label without reading evidence. The pasted Gemini report used a different reported shortcut and obtained lower scores. Preserve those as separate experiments. Here each matched group has the same final message in four contexts. There are two supported drafts and two cases that must ask. The model must connect the named work to a folder and the user's approval. A conflicting but resolved case still requires a draft. Group members stay together in sampled training and evaluation panels.

**Measured limitations.** Seven lightweight classifiers scored 50% on the balanced binary diagnostic in both development and test. The cap is 60%. This says little about other forms of leakage. A message-only four-class classifier still reached 83.96% on the development controls and 70.58% overall. The 25,966 training rows contain only 8,313 distinct last messages and 9,111 distinct target texts. There are 163 last messages shared with development, zero identical draft target texts shared with development, and no duplicate normalized full input packets across splits. Repeated runs on these templates cannot establish usefulness for real people.

**Next data revision.** Freeze this release. Independently author new tasks with a different vocabulary, non-folder authorization cues, genuine topic changes, noisy dictation, mixed languages, conflicting attachments and multiple plausible antecedents. Include hard drafts with no history and hard questions with rich but useless history. Use reviewers blind to the proposed answer. Keep one set sealed. Group translations, shared artifacts and rephrasings by origin before splitting. Record any removed cases and rerun leakage checks. A new manifest requires review, a new pin and a rebuilt notebook.

## 5. Models, training and cost

The initial candidates are [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) for low-cost iteration and [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) as a capacity comparison. Both publisher cards list Apache-2.0. The runner pins specific revisions. Preserve license notices and check applicable terms before distributing anything. The small model is the default for practical testing. No accuracy ranking has been established.

| Tokenizer | Training sequence tokens | Supervised tokens | Train p95 / max | Longest example across all splits |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 7,873,409 | 592,916 | 394 / 413 | 786 |
| Qwen3-4B-Instruct-2507 | 7,769,545 | 592,916 | 390 / 409 | 782 |

Both tokenizers processed every example locally. Maximum supervised length was 47 tokens on the regular splits and 91 on challenge, including the end token. Training refuses truncation at 1,536 tokens. Generation is greedy with a 256-token cap. The template disables optional reasoning output. Labels mask the full prompt and padding with -100. Only the assistant JSON and end token contribute to loss.

| Profile | Training rows | Validation loss rows | Generation panel | Expected updates, one epoch |
|---|---:|---:|---:|---:|
| Smoke | 32 | 16 | 16 | 2 |
| Pilot | 2,048 | 128 | 128 | 128 |
| Full | 25,966 | 512 | 512 | About 1,623 |

Use the [PEFT quantization workflow](https://huggingface.co/docs/peft/developer_guides/quantization) and [Transformers Trainer](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/trainer). Default NF4 uses double quantization and a LoRA adapter on linear layers, rank 16, alpha 32, dropout 0.05. Use bf16 compute where supported, otherwise fp16 for the quantized run. Unquantized bf16 is a separate experiment. The initial recipe uses one epoch, seed 42, gradient checkpointing, AdamW, learning rate 0.0001, cosine decay, warmup ratio 0.04 and gradient clipping at 1.0. Best validation loss selects a checkpoint within a run. Field-level and human evaluations decide whether that checkpoint is useful.

Hold precision, retrieval and decoding fixed for the first comparison. If errors persist, test one change per run on the pilot. Compare rank 8 versus 16 or half the learning rate only after recording the baseline. Make a separate run directory for each recipe. Freeze settings and repeat promising comparisons across seeds before selecting one. Try the larger model if the smaller one still fails with correct evidence. If a simple editor ties the adapter, keep the simpler path.

## 6. Human evidence and the personal track

The private data path is strictly local. The 526 original pairs contain 377 drafts, 127 questions and 22 chats. All are proposed meanings. Twenty-one event records contain zero explicit acceptances. Seven material references occur across seven Arc7 rows. Of 617 support links, one Agent7 link is missing from the evidence packet. The five Gemini review lists have 5, 8, 10, 14 and 16 entries but overlap to 19 distinct cases. These lists reflect different screening criteria. A flag is a reason to review, never a finding of guilt or a training label.

1. Run `python curate.py audit` in the original workstation lab to verify the snapshot. Use `python curate.py review --count 10` and `python curate.py status` for local review. Keep uncertain items unresolved. Opening the proposed interpretation after a first judgment reduces anchoring. Correct high-consequence examples first. The 200-meaning milestone is a review progress marker only.
2. Group by source conversation, alternative branch, task and artifact. Reconcile near duplicates and the missing Agent7 reference. Keep all fragments in quarantine. A project's topic alone cannot prove independence. Preserve the separate eight-case historical holdout outside the lab.
3. For future real sessions, record the user-approved input projection, exact draft text and parent, changes, acceptance digest, abandonment, usage consent and revocation. Save only when explicitly agreed. A confirmed interpretation is insufficient to train a writer. No current command exports private training examples.
4. Consider a separate personalized experiment only when enough independent, rights-cleared, explicitly accepted trajectories exist to train and reserve new evaluations. The earlier research suggested 500 to 1,000 as a planning range. Validate actual coverage through learning curves. Do not treat any count as consent. Keep dynamic facts in revocable notes. Separate withheld writers, threads and families. Never use a rejected draft as a positive answer.
5. Use [external references](DATA_SOURCES.md) independently. Smol-Constraints informs constraint design, RECAP evaluates context transfer, IFEval checks recipient answers and BPO supplies machine-written alternatives. The staged sample is filtered in source order. It is unsuited to official leaderboard scores. Nothing in staging is bundled.

## 7. Decision protocol

### Local measurements so far

| Method | Development action accuracy | Macro F1 | Checklist proxy | All four actions correct |
|---|---:|---:|---:|---:|
| Return the original as a draft | 57.15% | 0.182 | 4.40% | 0 / 640 |
| Offline editor rules | 62.14% | 0.453 | 12.01% | 0 / 640 |

The rules matched 18 of 24 challenge actions but only two of 24 passed the checklist. The checklist tests response validity, required fragments, forbidden changes and selected warning conditions. It can reject a faithful paraphrase and accept an unsupported implication. Inspect examples and review disagreements. The actual neural baseline is unmeasured.

### Model and retrieval comparisons

- Compare the same base against its adapter on identical IDs, order, evidence and decoding. Report invalid responses, cap hits, per-action precision and recall, macro F1, all-four action and checklist pass rates, lost constraints, changed identifiers, forbidden hits and new literals. Inspect the per-kind table. A better average cannot excuse a new severe scope or approval error.
- Use the paired output report to inspect family-weighted proxy change, bootstrap interval and sign test. Templates share structure. These summaries do not measure acceptance. Compare batch latency only at the same batch size. Run batch 1 separately for interactive latency and include retrieval, generation, validation, retries and human effort in total cost.
- Cross the chosen editor with last message only, visible history, scoped notes and manually selected evidence. Use separate clean contexts. If the editor succeeds with manually chosen facts but fails with retrieval, fix selection. If complete evidence still produces the wrong wording, fix the editor. If retrieved notes add no reliable gain, leave them optional.
- For downstream value, compare the original request and edited prompt on fresh, isolated recipients with identical authorized resources. Use safe tasks and no side effects. Blind the identity of the system. Count each missing draft as a miss when a prompt was required. Questions before the first draft are clarifications. Count later edits as corrections. Collect live acceptance separately from replay preference.

### Human panel and stopping conditions

Begin with 40 independent development families, spread over clear drafts, gaps, revisions, distracting context and no-task behavior. Freeze a separate set for the final decision. Use one paired result per independent family. The [panel tool](panel.py) takes local JSONL with exactly these fields. Example only:

```json
{"family":"demo-01","eligible":true,"raw_pass":false,"edited_pass":true,"accepted":true,"first_accepted":false,"all_constraints":true,"invented":false,"corrections":1,"severe":false,"leak":false}
```

Use `python panel.py` to estimate paired sample sizes or `python panel.py outcomes.jsonl` to score genuine judgments. At an assumed 20% discordance, 5 percentage-point gain, 80% power and two-sided 5% significance, the approximation suggests 626 independent pairs. Forty cases can expose failures but cannot settle that difference. Report uncertainty, excluded tasks and missing outcomes. Keep panel acceptance tied to the actual wording and never fill unobserved acceptance fields from synthetic data.

The panel recommends human review for promotion only when the observed gain is at least five percentage points, the paired bootstrap lower bound exceeds zero and the exact McNemar result is below 0.05. Any recorded severe error or leak blocks promotion. This is a proposed operating rule. The owner must also judge cost, speed, correction burden and accessibility. Stop immediately for cross-project exposure, unexpected execution, stale acceptance, or resurrection of a revoked note.

## 8. From the experiment to a product

| Milestone | Deliverable | Evidence required before expanding |
|---|---|---|
| A · Reproduce | Run the standalone notebook and archive the output. | Synthetic manifest, token counts and reports match. No private file is required. |
| B · Measure | Base, smoke reload and pilot comparison with fixed evidence. | Finite loss, reloadable adapter, raw generations and reviewed error examples. Investigate every new severe error. |
| C · Select | Compare smaller model, larger model and no-adapter alternative. | Paired development results, challenge review, wall time, memory and cost. Freeze one candidate before the full test. |
| D · Make review usable | Add a keyboard-accessible local interface over the same Python contract. | Raw input, evidence removal, live diff, correction, discard, resume, exact-version acceptance and deletion work across two tabs. Include stale, offline and revoked-source tests. |
| E · Test transfer | Run the independent human panel and fresh-recipient comparison. | Predeclared outcome, denominators, limitations and owner review. No execution on acceptance. |
| F · Integrate | Add one explicit host adapter, then a second only if valuable. | Run the same isolation, cancellation and portability checks in both. Keep background hooks and broad account access off. |
| G · Extend | Explore a smaller quantized deployment, optional speech and personalized behavior separately. | Recheck the exported runtime against the original model. For voice, score transcript errors separately from rewriting. For personalization, require a separate approved dataset and withdrawal process. |

**Day-to-day architecture.** Keep a single editing call for ordinary requests. Resolve exact references first. Apply project, branch, approval, freshness and revocation filters before keyword search. Pin active instructions and show omissions. Reject malformed outputs, flag literal changes and let the user edit the whole draft. Keep version and digest comparisons in a transaction. An accepted prompt does not authorize execution. Retained SQLite data is local plaintext. Deleting a session cannot remove previous exports. Keep unrelated sensitive work out of this prototype.

**Where research still pays off.** Assign independent reviewers to natural new tasks, source provenance, matched-template shortcuts, retrieval errors and recipient outcomes. Use one skeptical reviewer to challenge cases that add obligations. Keep the sealed set with its owner. Do not put an ongoing panel of models in the interactive path. Add semantic retrieval or a second inference call only after measuring a specific failure, its frequency and a net improvement.

**Current decision:** proceed with the single-GPU synthetic smoke experiment. Keep the first adapter experimental until it has been compared to the untuned model, reloaded successfully and passed the separate user and recipient checks.
